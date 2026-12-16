import { useCallback, useEffect, useRef, useState } from 'react'
import type { VoiceRecorderState } from '@/types'

export interface RecordedAudioPayload {
  blob: Blob
  filename: string
  mimeType: string
  durationSec: number
  peakLevel?: number
}

interface UseVoiceRecorderOptions {
  maxSeconds?: number
  onRecorded: (payload: RecordedAudioPayload) => void
  onError: (message: string) => void
}

function pickSupportedAudioFormat(): { mimeType: string; extension: string } {
  if (typeof MediaRecorder === 'undefined') {
    return { mimeType: '', extension: 'webm' }
  }
  const candidates: Array<{ mimeType: string; extension: string }> = [
    { mimeType: 'audio/webm;codecs=opus', extension: 'webm' },
    { mimeType: 'audio/webm', extension: 'webm' },
    { mimeType: 'audio/mp4', extension: 'mp4' },
    { mimeType: 'audio/ogg;codecs=opus', extension: 'ogg' },
  ]
  for (const item of candidates) {
    if (typeof MediaRecorder.isTypeSupported === 'function' && MediaRecorder.isTypeSupported(item.mimeType)) {
      return item
    }
  }
  return { mimeType: '', extension: 'webm' }
}

function mapMediaError(err: unknown): string {
  const name = err instanceof DOMException ? err.name : err instanceof Error ? err.name : ''
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
    return 'Microphone access was denied. Click the lock or microphone icon in your browser address bar, set Microphone to Allow, and try again.'
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No microphone was found. Please connect or enable a microphone and try again.'
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Your microphone is busy in another app. Close the other app and try again.'
  }
  return err instanceof Error ? err.message : 'Unable to start microphone recording.'
}

export function formatVoiceTimer(seconds: number): string {
  const clamped = Math.max(0, Math.floor(seconds))
  const mins = Math.floor(clamped / 60)
  const secs = clamped % 60
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
}

const NON_VOICE_INPUT_RE =
  /\b(stereo\s*mix|what\s*u\s*hear|wave\s*out|loopback|cable\s*output|voicemeeter|blackhole|soundflower|virtual\s*audio)\b/i

export function isNonVoiceAudioInput(label: string): boolean {
  return NON_VOICE_INPUT_RE.test((label || '').trim())
}

export function pickBestPhysicalMicrophone(devices: MediaDeviceInfo[]): MediaDeviceInfo | undefined {
  const candidates = devices.filter(
    (d) =>
      d.kind === 'audioinput' &&
      Boolean(d.deviceId) &&
      Boolean(d.label?.trim()) &&
      !isNonVoiceAudioInput(d.label),
  )
  if (candidates.length === 0) return undefined

  const concrete = candidates.filter(
    (d) => d.deviceId !== 'default' && d.deviceId !== 'communications',
  )
  const pool = concrete.length > 0 ? concrete : candidates

  const score = (d: MediaDeviceInfo): number => {
    const lbl = d.label.toLowerCase()
    let s = 0
    if (/\b(microphone|mic|array)\b/.test(lbl)) s += 3
    if (/\b(headset|hands-free|airpods|buds|usb|webcam|realtek)\b/.test(lbl)) s += 2
    if (d.deviceId !== 'default' && d.deviceId !== 'communications') s += 1
    return s
  }

  return [...pool].sort((a, b) => score(b) - score(a))[0]
}

async function getRawMicStream(deviceId?: string): Promise<MediaStream> {
  const constraints: MediaTrackConstraints = {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: true,
    ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
  }
  try {
    // Disable aggressive WebRTC AEC/NS gating so soft/non-English speech on Windows mics is preserved.
    return await navigator.mediaDevices.getUserMedia({ audio: constraints })
  } catch (err) {
    const name = err instanceof DOMException ? err.name : err instanceof Error ? err.name : ''
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
      throw err
    }
    return navigator.mediaDevices.getUserMedia(
      deviceId ? { audio: { deviceId: { exact: deviceId } } } : { audio: true },
    )
  }
}

async function listAudioInputs(): Promise<MediaDeviceInfo[]> {
  if (typeof navigator.mediaDevices.enumerateDevices !== 'function') {
    return []
  }
  try {
    return await navigator.mediaDevices.enumerateDevices()
  } catch {
    return []
  }
}

async function openAudioStream(): Promise<MediaStream> {
  // Proactively skip Stereo Mix / speaker loopback if device labels are already visible.
  const initialDevices = await listAudioInputs()
  const defaultDev = initialDevices.find((d) => d.kind === 'audioinput' && d.deviceId === 'default')
  if (defaultDev?.label && isNonVoiceAudioInput(defaultDev.label)) {
    const physical = pickBestPhysicalMicrophone(initialDevices)
    if (physical) {
      return getRawMicStream(physical.deviceId)
    }
  }

  const stream = await getRawMicStream()
  const firstTrack = typeof stream.getAudioTracks === 'function' ? stream.getAudioTracks()[0] : undefined
  const trackLabel = firstTrack?.label?.trim() || ''

  if (trackLabel && isNonVoiceAudioInput(trackLabel)) {
    // Permission was just granted, so enumerateDevices() now exposes physical mic labels.
    for (const t of stream.getTracks()) t.stop()
    const devices = await listAudioInputs()
    const physical = pickBestPhysicalMicrophone(devices)
    if (!physical) {
      throw new Error(
        `Chrome/Edge opened "${trackLabel}" (speaker loopback, not a voice mic) and no active Microphone was found. Enable your Microphone in Windows Sound Settings -> Input / Recording.`,
      )
    }
    return getRawMicStream(physical.deviceId)
  }

  return stream
}

export function useVoiceRecorder({
  maxSeconds = 60,
  onRecorded,
  onError,
}: UseVoiceRecorderOptions) {
  const [recorderState, setRecorderState] = useState<VoiceRecorderState>('idle')
  const [elapsedSec, setElapsedSec] = useState(0)
  const [audioLevel, setAudioLevel] = useState(0)

  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<BlobPart[]>([])
  const timerRef = useRef<number | null>(null)
  const levelIntervalRef = useRef<number | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const startedAtRef = useRef<number>(0)
  const cancelledRef = useRef<boolean>(false)
  const peakRmsRef = useRef<number>(0)
  const analyserSamplesRef = useRef<number>(0)

  const cleanupCaptureResources = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (levelIntervalRef.current !== null) {
      window.clearInterval(levelIntervalRef.current)
      levelIntervalRef.current = null
    }
    if (audioContextRef.current) {
      void audioContextRef.current.close().catch(() => {})
      audioContextRef.current = null
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop()
      }
      streamRef.current = null
    }
    setAudioLevel(0)
  }, [])

  useEffect(() => {
    return () => {
      cancelledRef.current = true
      if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
        try {
          mediaRecorderRef.current.stop()
        } catch {
          // ignore cleanup stop errors
        }
      }
      cleanupCaptureResources()
    }
  }, [cleanupCaptureResources])

  const stopRecording = useCallback(() => {
    const rec = mediaRecorderRef.current
    if (rec && rec.state === 'recording') {
      try {
        rec.stop()
      } catch {
        cleanupCaptureResources()
        setRecorderState('idle')
      }
    }
  }, [cleanupCaptureResources])

  const startRecording = useCallback(async () => {
    if (recorderState === 'recording' || recorderState === 'processing') {
      return
    }
    if (
      typeof navigator === 'undefined' ||
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.getUserMedia !== 'function' ||
      typeof MediaRecorder === 'undefined'
    ) {
      const msg = 'Voice recording is not supported in this browser. Please use Chrome, Edge, Firefox, or Safari over localhost/HTTPS.'
      setRecorderState('error')
      onError(msg)
      return
    }

    try {
      cancelledRef.current = false
      peakRmsRef.current = 0
      analyserSamplesRef.current = 0
      const stream = await openAudioStream()

      const audioTrack = typeof stream.getAudioTracks === 'function' ? stream.getAudioTracks()[0] : undefined
      const activeMicLabel = audioTrack?.label?.trim() || 'Default microphone'
      if (audioTrack && audioTrack.muted) {
        for (const t of stream.getTracks()) t.stop()
        setRecorderState('error')
        onError(
          `Your microphone ("${activeMicLabel}") appears to be muted in your system or browser settings. Unmute your mic and try again.`,
        )
        return
      }
      streamRef.current = stream
      chunksRef.current = []

      let recordStream: MediaStream = stream

      // Live raw microphone level meter + soft-mic gain normalization into MediaRecorder
      try {
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
        if (AudioCtx) {
          const ctx = new AudioCtx()
          audioContextRef.current = ctx
          if (ctx.state === 'suspended') {
            void ctx.resume().catch(() => {})
          }
          const source = ctx.createMediaStreamSource(stream)
          const analyser = ctx.createAnalyser()
          analyser.fftSize = 256
          source.connect(analyser)

          if (
            typeof ctx.createGain === 'function' &&
            typeof ctx.createDynamicsCompressor === 'function' &&
            typeof ctx.createMediaStreamDestination === 'function'
          ) {
            const gain = ctx.createGain()
            gain.gain.value = 2.2
            const compressor = ctx.createDynamicsCompressor()
            const dest = ctx.createMediaStreamDestination()
            source.connect(gain)
            gain.connect(compressor)
            compressor.connect(dest)
            recordStream = dest.stream
          }

          const data = new Uint8Array(analyser.frequencyBinCount)
          levelIntervalRef.current = window.setInterval(() => {
            if (ctx.state === 'suspended') {
              void ctx.resume().catch(() => {})
              return
            }
            if (ctx.state !== 'running') return
            analyserSamplesRef.current += 1
            analyser.getByteTimeDomainData(data)
            let sum = 0
            for (let i = 0; i < data.length; i += 1) {
              const v = (data[i] - 128) / 128
              sum += v * v
            }
            const rms = Math.sqrt(sum / data.length)
            if (rms > peakRmsRef.current) {
              peakRmsRef.current = rms
            }
            setAudioLevel(Math.min(1, rms * 3.5))
          }, 80)
        }
      } catch {
        // Audio metering/boost is optional; recording continues cleanly on raw stream
      }

      const { mimeType, extension } = pickSupportedAudioFormat()
      const recorder = mimeType
        ? new MediaRecorder(recordStream, { mimeType })
        : new MediaRecorder(recordStream)
      mediaRecorderRef.current = recorder
      startedAtRef.current = Date.now()
      setElapsedSec(0)
      setRecorderState('recording')

      recorder.ondataavailable = (ev: BlobEvent) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data)
        }
      }

      recorder.onstop = () => {
        const durationSec = Math.max(0, (Date.now() - startedAtRef.current) / 1000)
        const activeMime = recorder.mimeType || mimeType || 'audio/webm'
        const blob = new Blob(chunksRef.current, { type: activeMime })
        const peakRms = peakRmsRef.current
        const hasPeakMeter = analyserSamplesRef.current >= 3
        chunksRef.current = []
        cleanupCaptureResources()

        if (cancelledRef.current) {
          setRecorderState('idle')
          return
        }
        if (blob.size === 0 || durationSec < 0.25) {
          setRecorderState('error')
          onError('No audio was captured. Please speak clearly for at least a second and try again.')
          return
        }
        if (hasPeakMeter && peakRms < 0.01) {
          const pct = (peakRms * 100).toFixed(1)
          setRecorderState('error')
          onError(
            `Only quiet background noise (${pct}%) was captured from "${activeMicLabel}". Check that this mic isn't muted (keyboard/Windows Sound) or switch the default mic via the browser address-bar icon.`,
          )
          return
        }

        const ext = activeMime.includes('mp4')
          ? 'mp4'
          : activeMime.includes('ogg')
            ? 'ogg'
            : extension
        setRecorderState('processing')
        onRecorded({
          blob,
          filename: `voice-input.${ext}`,
          mimeType: activeMime,
          durationSec,
          peakLevel: hasPeakMeter ? peakRms : undefined,
        })
      }

      recorder.onerror = () => {
        cleanupCaptureResources()
        setRecorderState('error')
        onError('Recording failed unexpectedly. Please check your microphone and try again.')
      }

      timerRef.current = window.setInterval(() => {
        const secs = Math.floor((Date.now() - startedAtRef.current) / 1000)
        setElapsedSec(secs)
        if (secs >= maxSeconds) {
          stopRecording()
        }
      }, 250)

      recorder.start()
    } catch (err) {
      cleanupCaptureResources()
      setRecorderState('error')
      onError(mapMediaError(err))
    }
  }, [cleanupCaptureResources, maxSeconds, onError, onRecorded, recorderState, stopRecording])

  return {
    recorderState,
    setRecorderState,
    elapsedSec,
    audioLevel,
    startRecording,
    stopRecording,
  }
}
