import { useState } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, api } from '@/api/client'
import { Composer } from '@/features/chat/Composer'
import { useChatStore } from '@/store/useChatStore'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'

class MockMediaRecorder {
  static isTypeSupported = vi.fn(() => true)
  mimeType = 'audio/webm;codecs=opus'
  state: RecordingState = 'inactive'
  ondataavailable: ((ev: BlobEvent) => void) | null = null
  onstop: (() => void) | null = null
  onerror: (() => void) | null = null

  start() {
    this.state = 'recording'
  }

  stop() {
    this.state = 'inactive'
    if (this.ondataavailable) {
      this.ondataavailable({ data: new Blob(['fake-audio'], { type: this.mimeType }) } as BlobEvent)
    }
    if (this.onstop) {
      this.onstop()
    }
  }
}

function ComposerHarness({ initial = '' }: { initial?: string }) {
  const [value, setValue] = useState(initial)
  return <Composer inputValue={value} setInputValue={setValue} />
}

describe('Composer voice input', () => {
  afterEach(() => {
    cleanup()
  })

  beforeEach(() => {
    vi.restoreAllMocks()
    useChatStore.setState({
      isStreaming: false,
      pendingAttachments: [],
      sendMessage: vi.fn(),
    })
    useWorkspaceStore.setState({
      activeChatId: null,
      draftThinkMode: false,
      thinkModeByChat: {},
    })
  })

  it('appends translated Hindi text to existing input, focuses textarea, shows chip, and does NOT auto-send', async () => {
    const sendMock = vi.fn()
    useChatStore.setState({ sendMessage: sendMock })

    const stopTrack = vi.fn()
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockResolvedValue({
          getTracks: () => [{ stop: stopTrack }],
        }),
      },
    })
    vi.stubGlobal('MediaRecorder', MockMediaRecorder)

    const transcribeSpy = vi.spyOn(api, 'transcribeVoice').mockResolvedValue({
      text: 'इस समझौते की अंतिम तारीख क्या है?',
      detected_language: 'hi',
      needs_review: false,
    })

    const baseTime = Date.now()
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(baseTime)

    render(<ComposerHarness initial="Please check:" />)

    const micBtn = screen.getByRole('button', { name: 'Start voice input' })
    await act(async () => {
      fireEvent.click(micBtn)
    })

    const stopBtn = await screen.findByRole('button', { name: 'Stop recording' })

    // Advance clock past minimum 250ms clip duration check before stopping
    nowSpy.mockReturnValue(baseTime + 1500)

    await act(async () => {
      fireEvent.click(stopBtn)
    })

    await waitFor(() => {
      expect(transcribeSpy).toHaveBeenCalledTimes(1)
    })

    const textarea = screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement
    await waitFor(() => {
      expect(textarea.value).toBe('Please check: इस समझौते की अंतिम तारीख क्या है?')
    })
    await waitFor(() => {
      expect(document.activeElement).toBe(textarea)
    })

    // Must NOT auto-send
    expect(sendMock).not.toHaveBeenCalled()

    // Chip shows Voice input (Hindi) · Undo (no translation step)
    expect(screen.getByText(/Voice input \(Hindi\)/i)).toBeTruthy()
    expect(screen.queryByText(/Translated from/i)).toBeNull()

    // Undo removes ONLY the pasted segment while preserving existing typed text
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(textarea.value).toBe('Please check:')
  })

  it('disables the microphone button while bot response is streaming', () => {
    useChatStore.setState({ isStreaming: true })
    render(<ComposerHarness />)

    const micBtn = screen.getByRole('button', { name: 'Start voice input' }) as HTMLButtonElement
    expect(micBtn.disabled).toBe(true)
  })

  it('shows warning review style for Odia transcripts with original text viewable', async () => {
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockResolvedValue({
          getTracks: () => [{ stop: vi.fn() }],
        }),
      },
    })
    vi.stubGlobal('MediaRecorder', MockMediaRecorder)

    vi.spyOn(api, 'transcribeVoice').mockResolvedValue({
      text: 'ମୋର ବ୍ୟାଙ୍କ ଲୋନ୍ ବିଷୟରେ କୁହନ୍ତୁ।',
      detected_language: 'or',
      needs_review: true,
    })

    const baseTime = Date.now()
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(baseTime)

    render(<ComposerHarness />)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Start voice input' }))
    })
    const stopBtn = await screen.findByRole('button', { name: 'Stop recording' })
    nowSpy.mockReturnValue(baseTime + 1500)
    await act(async () => {
      fireEvent.click(stopBtn)
    })

    await waitFor(() => {
      expect(screen.getByText(/Please check before sending\./i)).toBeTruthy()
    })
    expect(screen.getByText(/Voice input \(Odia\)/i)).toBeTruthy()
    const textarea = screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement
    expect(textarea.value).toBe('ମୋର ବ୍ୟାଙ୍କ ଲୋନ୍ ବିଷୟରେ କୁହନ୍ତୁ।')
  })

  it('rejects silent mic input locally with mic device label without calling transcribe API', async () => {
    useToastStore.setState({ toasts: [] })
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockResolvedValue({
          getAudioTracks: () => [{ muted: true, label: 'Headset Mic (Realtek)' }],
          getTracks: () => [{ stop: vi.fn() }],
        }),
      },
    })
    vi.stubGlobal('MediaRecorder', MockMediaRecorder)

    const transcribeSpy = vi.spyOn(api, 'transcribeVoice')
    render(<ComposerHarness />)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Start voice input' }))
    })

    expect(transcribeSpy).not.toHaveBeenCalled()
    const textarea = screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement
    expect(textarea.value).toBe('')
    const toasts = useToastStore.getState().toasts
    expect(toasts[toasts.length - 1]?.message).toContain('Headset Mic (Realtek)')
  })

  it('hides voice dropdown options and starts a fresh recording on 400 retry', async () => {
    useToastStore.setState({ toasts: [] })

    const getUserMediaMock = vi.fn().mockResolvedValue({
      getAudioTracks: () => [{ muted: false }],
      getTracks: () => [{ stop: vi.fn() }],
    })
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: getUserMediaMock,
      },
    })
    vi.stubGlobal('MediaRecorder', MockMediaRecorder)

    const transcribeSpy = vi
      .spyOn(api, 'transcribeVoice')
      .mockRejectedValueOnce(new ApiError('No clear speech was heard.', 400))

    const baseTime = Date.now()
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(baseTime)

    render(<ComposerHarness />)

    expect(screen.queryByLabelText('Microphone device')).toBeNull()
    expect(screen.queryByLabelText('Voice input language')).toBeNull()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Start voice input' }))
    })
    expect(getUserMediaMock).toHaveBeenCalledTimes(1)

    const stopBtn = await screen.findByRole('button', { name: 'Stop recording' })
    nowSpy.mockReturnValue(baseTime + 1500)
    await act(async () => {
      fireEvent.click(stopBtn)
    })

    await waitFor(() => {
      expect(transcribeSpy).toHaveBeenCalledTimes(1)
    })
    const toasts = useToastStore.getState().toasts
    expect(toasts.length).toBeGreaterThan(0)
    const latestToast = toasts[toasts.length - 1]
    expect(latestToast.action?.label).toBe('Retry')

    // Clicking Retry on a 400 error starts a fresh recording rather than re-submitting old blob
    await act(async () => {
      latestToast.action?.onClick()
    })
    expect(getUserMediaMock).toHaveBeenCalledTimes(2)
    expect(transcribeSpy).toHaveBeenCalledTimes(1)
  })

  it('automatically bypasses Windows Stereo Mix and switches to a real physical microphone', async () => {
    const stopLoopback = vi.fn()
    const stopReal = vi.fn()
    const getUserMediaMock = vi
      .fn()
      .mockResolvedValueOnce({
        getAudioTracks: () => [{ muted: false, label: 'Stereo Mix (Realtek(R) Audio)' }],
        getTracks: () => [{ stop: stopLoopback }],
      })
      .mockResolvedValueOnce({
        getAudioTracks: () => [{ muted: false, label: 'Microphone Array (Realtek(R) Audio)' }],
        getTracks: () => [{ stop: stopReal }],
      })

    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: getUserMediaMock,
        enumerateDevices: vi
          .fn()
          .mockResolvedValueOnce([
            { kind: 'audioinput', deviceId: 'default', label: '' },
            { kind: 'audioinput', deviceId: 'real-mic-1', label: '' },
          ])
          .mockResolvedValue([
            { kind: 'audioinput', deviceId: 'default', label: 'Default - Stereo Mix (Realtek(R) Audio)' },
            { kind: 'audioinput', deviceId: 'stereo-1', label: 'Stereo Mix (Realtek(R) Audio)' },
            { kind: 'audioinput', deviceId: 'real-mic-1', label: 'Microphone Array (Realtek(R) Audio)' },
          ]),
      },
    })
    vi.stubGlobal('MediaRecorder', MockMediaRecorder)

    const transcribeSpy = vi.spyOn(api, 'transcribeVoice').mockResolvedValue({
      text: 'Hello from real mic',
      detected_language: 'en',
      needs_review: false,
    })

    const baseTime = Date.now()
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(baseTime)

    render(<ComposerHarness />)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Start voice input' }))
    })

    expect(getUserMediaMock).toHaveBeenCalledWith(
      expect.objectContaining({
        audio: expect.objectContaining({ deviceId: { exact: 'real-mic-1' } }),
      }),
    )

    const stopBtn = await screen.findByRole('button', { name: 'Stop recording' })
    nowSpy.mockReturnValue(baseTime + 1500)
    await act(async () => {
      fireEvent.click(stopBtn)
    })

    await waitFor(() => {
      expect(transcribeSpy).toHaveBeenCalledTimes(1)
    })
    const textarea = screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement
    expect(textarea.value).toBe('Hello from real mic')
  })

  it('shows clear Windows Sound error if only Stereo Mix is enabled with no physical mic', async () => {
    useToastStore.setState({ toasts: [] })
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockResolvedValue({
          getAudioTracks: () => [{ muted: false, label: 'Stereo Mix (Realtek(R) Audio)' }],
          getTracks: () => [{ stop: vi.fn() }],
        }),
        enumerateDevices: vi.fn().mockResolvedValue([
          { kind: 'audioinput', deviceId: 'default', label: 'Default - Stereo Mix (Realtek(R) Audio)' },
          { kind: 'audioinput', deviceId: 'stereo-1', label: 'Stereo Mix (Realtek(R) Audio)' },
        ]),
      },
    })
    vi.stubGlobal('MediaRecorder', MockMediaRecorder)

    const transcribeSpy = vi.spyOn(api, 'transcribeVoice')
    render(<ComposerHarness />)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Start voice input' }))
    })

    expect(transcribeSpy).not.toHaveBeenCalled()
    const toasts = useToastStore.getState().toasts
    expect(toasts[toasts.length - 1]?.message).toContain('Stereo Mix (Realtek(R) Audio)')
    expect(toasts[toasts.length - 1]?.message).toContain('Windows Sound Settings')
  })
})
