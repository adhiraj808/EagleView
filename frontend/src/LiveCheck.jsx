import { useCallback, useEffect, useRef, useState } from 'react'
import { describe, LEVELS } from './api'
import Boxes from './Boxes'

const SEND_WIDTH = 960
const ALARM_HOLD = 1500 // keep an alarm on screen this long, so one missed frame does not hide it

export default function LiveCheck({ onCloseLook }) {
  const video = useRef(null)
  const picker = useRef(null)
  const session = useRef(null)
  const [source, setSource] = useState(null) // null | 'camera' | 'video'
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [sound, setSound] = useState(true)
  const soundOn = useRef(true)

  const stop = useCallback(() => {
    session.current?.close()
    session.current = null
    setSource(null)
    setResult(null)
  }, [])

  useEffect(() => () => session.current?.close(), [])

  async function start(kind, file) {
    stop()
    setError(null)
    const element = video.current
    let stream = null
    let url = null
    try {
      if (kind === 'camera') {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 } }, audio: false })
        element.srcObject = stream
      } else {
        url = URL.createObjectURL(file)
        element.srcObject = null
        element.src = url
        element.loop = true
      }
      await element.play()
    } catch (problem) {
      stream?.getTracks().forEach((track) => track.stop())
      if (url) URL.revokeObjectURL(url)
      setError(
        problem.name === 'NotAllowedError'
          ? 'Camera access is blocked. Allow it from the icon in the address bar, then start again.'
          : problem.name === 'NotFoundError'
            ? 'No camera found. Connect one, or play a video file instead.'
            : kind === 'video'
              ? 'This video can’t be played in the browser. Use an MP4 or WebM file.'
              : 'The camera could not start. Close other apps that use it, then start again.',
      )
      return
    }

    const alarm = createAlarm()
    const canvas = document.createElement('canvas')
    const socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/live`)
    let closed = false
    let lastAlarm = { time: 0, result: null }

    const send = () => {
      if (closed || socket.readyState !== WebSocket.OPEN) return
      const scale = Math.min(1, SEND_WIDTH / element.videoWidth)
      canvas.width = Math.round(element.videoWidth * scale)
      canvas.height = Math.round(element.videoHeight * scale)
      canvas.getContext('2d').drawImage(element, 0, 0, canvas.width, canvas.height)
      canvas.toBlob((blob) => !closed && blob && socket.send(blob), 'image/jpeg', 0.85)
    }
    socket.onopen = send
    socket.onmessage = (event) => {
      if (closed) return
      const next = JSON.parse(event.data)
      if (next.error) {
        setError(next.error)
        return
      }
      const time = performance.now()
      if (next.verdict === 'harmful') {
        if (soundOn.current && time - lastAlarm.time > ALARM_HOLD) alarm.beep()
        lastAlarm = { time, result: next }
        setResult(next)
      } else if (time - lastAlarm.time < ALARM_HOLD) {
        setResult({ ...lastAlarm.result, detections: next.detections, held: lastAlarm.result })
      } else {
        setResult(next)
      }
      requestAnimationFrame(send)
    }
    socket.onclose = () => {
      if (closed) return
      setError((old) => old ?? 'The connection to the server was lost. Start again when it is running.')
      stop()
    }
    session.current = {
      close() {
        closed = true
        socket.close()
        alarm.close()
        element.pause()
        element.srcObject = null
        element.removeAttribute('src')
        stream?.getTracks().forEach((track) => track.stop())
        if (url) URL.revokeObjectURL(url)
      },
    }
    setSource(kind)
  }

  function closeLook() {
    const canvas = document.createElement('canvas')
    canvas.width = video.current.videoWidth
    canvas.height = video.current.videoHeight
    canvas.getContext('2d').drawImage(video.current, 0, 0)
    canvas.toBlob((blob) => onCloseLook(new File([blob], 'Live frame.jpg', { type: 'image/jpeg' })), 'image/jpeg', 0.95)
  }

  const verdict = source && result ? result.verdict : 'idle'
  return (
    <div className="workspace">
      <section className="stage" aria-label="Live picture">
        <input
          ref={picker}
          type="file"
          accept="video/*"
          hidden
          onChange={(event) => {
            const [file] = event.target.files
            if (file) start('video', file)
            event.target.value = ''
          }}
        />
        <div className="canvas" hidden={!source}>
          <div className="frame">
            <video ref={video} muted playsInline />
            {result && <Boxes items={result.detections} />}
          </div>
        </div>
        {!source && (
          <div className="drop drop-live">
            <strong>Watch a camera or a video</strong>
            <span>Every frame is checked on this computer. Nothing is uploaded or saved.</span>
            <div>
              <button type="button" className="button button-main" onClick={() => start('camera')}>
                Start camera
              </button>
              <button type="button" className="button" onClick={() => picker.current.click()}>
                Play a video file
              </button>
            </div>
          </div>
        )}
        {source && (
          <div className="toolbar">
            <button type="button" className="button button-main" onClick={closeLook}>
              Look closer at this frame
            </button>
            <button type="button" className="button" onClick={stop}>
              Stop
            </button>
            <label className="switch">
              <input
                type="checkbox"
                checked={sound}
                onChange={(event) => {
                  soundOn.current = event.target.checked
                  setSound(event.target.checked)
                }}
              />
              Alarm sound
            </label>
            {result && <p>{Math.round(result.ms)} ms per frame</p>}
          </div>
        )}
      </section>
      <aside className={`verdict verdict-${verdict}`} aria-live="assertive">
        <header>
          <h1>{verdict === 'idle' ? (source ? 'Starting' : 'Not watching') : LEVELS[verdict].word}</h1>
          <p>
            {error ??
              (verdict === 'idle'
                ? source
                  ? 'Waiting for the first frame.'
                  : 'Start a camera or play a video to begin.'
                : describe(result.held ?? result))}
          </p>
        </header>
        {source && (
          <p className="note">
            Live checking is quick and skips your remembered items. Look closer at a frame to compare it with them.
          </p>
        )}
      </aside>
    </div>
  )
}

function createAlarm() {
  const audio = new AudioContext()
  return {
    beep() {
      const start = audio.currentTime
      for (const [offset, pitch] of [
        [0, 880],
        [0.2, 660],
      ]) {
        const tone = audio.createOscillator()
        const volume = audio.createGain()
        tone.frequency.value = pitch
        volume.gain.setValueAtTime(0.25, start + offset)
        volume.gain.exponentialRampToValueAtTime(0.001, start + offset + 0.18)
        tone.connect(volume).connect(audio.destination)
        tone.start(start + offset)
        tone.stop(start + offset + 0.18)
      }
    },
    close: () => audio.close(),
  }
}
