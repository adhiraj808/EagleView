import { useRef, useState } from 'react'
import { describe, LEVELS, nameOf, percent, request, whenOf } from './api'
import Boxes from './Boxes'

export default function PhotoCheck({ photo, status, items, onSaved }) {
  const { phase, url, result, error, check } = photo
  const picker = useRef(null)
  const [dropping, setDropping] = useState(false)
  const [selection, setSelection] = useState(null)
  const [marking, setMarking] = useState(false)

  // A selection belongs to one scan, so results from an older photo never leak into a new one.
  const selected = selection && selection.scan === result?.id ? selection : null
  const isMarking = marking && phase === 'done'

  function choose(files) {
    const [file] = files ?? []
    if (!file) return
    setMarking(false)
    check(file)
  }

  return (
    <div className="workspace">
      <section
        className={`stage${dropping ? ' stage-dropping' : ''}`}
        aria-label="Photo"
        onDragOver={(event) => {
          event.preventDefault()
          setDropping(true)
        }}
        onDragLeave={() => setDropping(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDropping(false)
          choose(event.dataTransfer.files)
        }}
      >
        <input
          ref={picker}
          type="file"
          accept="image/*"
          hidden
          onChange={(event) => {
            choose(event.target.files)
            event.target.value = ''
          }}
        />
        {phase === 'empty' ? (
          <button type="button" className="drop" onClick={() => picker.current.click()}>
            <strong>Choose a photo to check</strong>
            <span>or drop one here</span>
          </button>
        ) : (
          <>
            <div className="canvas">
              <MarkArea
                active={isMarking}
                onMarked={(box) => {
                  setMarking(false)
                  setSelection({ scan: result.id, box, label: '' })
                }}
              >
                <img src={url} alt="The photo being checked" draggable={false} />
                {phase === 'checking' && <div className="sweep" />}
                {phase === 'done' && !isMarking && (
                  <>
                    <Boxes
                      items={result.detections}
                      active={selected?.index}
                      onPick={(index) => setSelection(pick(result, index))}
                    />
                    {selected && selected.index === undefined && (
                      <Boxes items={[{ title: 'Marked item', level: 'marked', confidence: 0, box: selected.box }]} />
                    )}
                  </>
                )}
              </MarkArea>
            </div>
            <div className="toolbar">
              <button type="button" className="button button-main" onClick={() => picker.current.click()}>
                Check another photo
              </button>
              {phase === 'done' && (
                <button type="button" className="button" onClick={() => setMarking(!isMarking)}>
                  {isMarking ? 'Cancel marking' : 'Mark an item yourself'}
                </button>
              )}
              {isMarking && <p>Drag a box around the item in the photo.</p>}
              {phase === 'done' && !isMarking && <p>Checked in {Math.round(result.ms)} ms</p>}
            </div>
          </>
        )}
      </section>

      <aside className={`verdict verdict-${phase === 'done' ? result.verdict : 'idle'}`} aria-live="polite">
        {phase === 'empty' && <Guide status={status} />}
        {phase === 'checking' && (
          <header>
            <h1>Checking</h1>
            <p>Looking at the whole photo, then closer at each part.</p>
          </header>
        )}
        {phase === 'failed' && (
          <header>
            <h1>Not checked</h1>
            <p>{error}</p>
          </header>
        )}
        {phase === 'done' && (
          <>
            <header>
              <h1>{LEVELS[result.verdict].word}</h1>
              <p>{describe(result)}</p>
            </header>
            <ul className="findings">
              {result.detections.map((item, index) => (
                <Finding
                  key={index}
                  item={item}
                  url={url}
                  open={selected?.index === index}
                  onOpen={() => setSelection(selected?.index === index ? null : pick(result, index))}
                >
                  <SaveItem key={result.id} selection={selected} items={items} onSaved={onSaved} />
                </Finding>
              ))}
              {selected && selected.index === undefined && (
                <li className="finding finding-open">
                  <div className="finding-row">
                    <Crop url={url} box={selected.box} />
                    <div>
                      <strong>Marked item</strong>
                      <span>Name it so EagleView knows it next time.</span>
                    </div>
                  </div>
                  <SaveItem key={selected.box.join()} selection={selected} items={items} onSaved={onSaved} />
                </li>
              )}
            </ul>
          </>
        )}
      </aside>
    </div>
  )
}

const pick = (result, index) => ({
  scan: result.id,
  index,
  box: result.detections[index].box ?? [0, 0, 1, 1],
  label: result.detections[index].remembered?.name ?? '',
  verdict: result.detections[index].remembered?.verdict ?? (result.detections[index].level === 'safe' ? 'safe' : 'harmful'),
})

function Guide({ status }) {
  const groups = [
    ['harmful', 'Raises an alarm'],
    ['check', 'Asks you to check'],
    ['safe', 'Known to be safe'],
  ]
  return (
    <>
      <header>
        <h1>Ready</h1>
        <p>Check a photo to see whether it shows something harmful.</p>
      </header>
      {status?.classes?.length > 0 && (
        <dl className="guide">
          {groups.filter(([level]) => status.classes.some((item) => item.level === level)).map(([level, title]) => (
            <div key={level} className={`guide-${level}`}>
              <dt>{title}</dt>
              <dd>
                {status.classes
                  .filter((item) => item.level === level)
                  .map((item) => item.name)
                  .join(', ')}
              </dd>
            </div>
          ))}
        </dl>
      )}
      {status?.old_model && (
        <p className="note">
          The new model is still being trained. For now, results come from the old YOLOv3 model, and naming items is
          not available.
        </p>
      )}
      {status && !status.ready && (
        <p className="note">The detection model is still loading, or has not been trained yet.</p>
      )}
    </>
  )
}

function Finding({ item, url, open, onOpen, children }) {
  const { remembered } = item
  return (
    <li className={`finding${open ? ' finding-open' : ''}`}>
      <div className="finding-row">
        <Crop url={url} box={item.box ?? [0, 0, 1, 1]} />
        <div>
          <strong>{nameOf(item)}</strong>
          <span className={`tag tag-${item.level}`}>{LEVELS[item.level].tag}</span>
          {remembered ? (
            <span>
              You saved this as {remembered.verdict}. {percent(remembered.similarity)} match, last seen{' '}
              {whenOf(remembered.last_seen)}.
            </span>
          ) : (
            <span>{percent(item.confidence)} sure</span>
          )}
        </div>
        <button type="button" className="button button-small" aria-expanded={open} onClick={onOpen}>
          {open ? 'Close' : remembered ? 'Add an angle' : 'Name it'}
        </button>
      </div>
      {open && children}
    </li>
  )
}

function SaveItem({ selection, items, onSaved }) {
  const [name, setName] = useState(selection.label)
  const [verdict, setVerdict] = useState(selection.verdict ?? 'safe')
  const [state, setState] = useState({ phase: 'edit' })

  async function save(event) {
    event.preventDefault()
    setState({ phase: 'saving' })
    try {
      const item = await request('/api/items', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scan_id: selection.scan, box: selection.box, name, verdict }),
      })
      setState({ phase: 'saved', item })
      onSaved()
    } catch (error) {
      setState({ phase: 'edit', error: error.message })
    }
  }

  if (state.phase === 'saved') {
    const count = state.item.views.length
    return (
      <p className="saved">
        Saved {state.item.name} as {state.item.verdict}, {count} {count === 1 ? 'angle' : 'angles'} so far.{' '}
        {count < 3 && 'Add photos from other sides to make it easier to recognise.'}
      </p>
    )
  }
  return (
    <form className="save" onSubmit={save}>
      <label>
        Name
        <input
          value={name}
          onChange={(event) => setName(event.target.value)}
          placeholder="Kitchen knife, toy pistol"
          list="known-items"
          maxLength={60}
          required
          autoFocus
        />
      </label>
      <datalist id="known-items">
        {items.map((item) => (
          <option key={item.id} value={item.name} />
        ))}
      </datalist>
      <fieldset>
        <legend>This item is</legend>
        {['harmful', 'safe'].map((value) => (
          <label key={value}>
            <input
              type="radio"
              name="verdict"
              value={value}
              checked={verdict === value}
              onChange={() => setVerdict(value)}
            />
            {LEVELS[value].word}
          </label>
        ))}
      </fieldset>
      {state.error && <p className="error">{state.error}</p>}
      <button type="submit" className="button button-main" disabled={state.phase === 'saving'}>
        {state.phase === 'saving' ? 'Saving' : 'Save item'}
      </button>
    </form>
  )
}

/** A close-up cut from the photo already in the browser. */
function Crop({ url, box }) {
  const draw = (canvas) => {
    if (!canvas) return
    const image = new Image()
    image.onload = () => {
      const [x1, y1, x2, y2] = box
      const side = Math.max((x2 - x1) * image.width, (y2 - y1) * image.height) * 1.15
      const left = ((x1 + x2) / 2) * image.width - side / 2
      const top = ((y1 + y2) / 2) * image.height - side / 2
      canvas.getContext('2d').drawImage(image, left, top, side, side, 0, 0, canvas.width, canvas.height)
    }
    image.src = url
  }
  return <canvas key={`${url}${box}`} ref={draw} width={128} height={128} className="crop" aria-hidden="true" />
}

/** Lets the user drag a box. Pointer events cover mouse, pen and touch. */
function MarkArea({ active, onMarked, children }) {
  const [drag, setDrag] = useState(null)

  const point = (event) => {
    const area = event.currentTarget.getBoundingClientRect()
    const clamp = (value) => Math.min(1, Math.max(0, value))
    return [clamp((event.clientX - area.left) / area.width), clamp((event.clientY - area.top) / area.height)]
  }
  const box = drag && [
    Math.min(drag.from[0], drag.to[0]),
    Math.min(drag.from[1], drag.to[1]),
    Math.max(drag.from[0], drag.to[0]),
    Math.max(drag.from[1], drag.to[1]),
  ]
  const handlers = active && {
    onPointerDown: (event) => {
      event.currentTarget.setPointerCapture(event.pointerId)
      setDrag({ from: point(event), to: point(event) })
    },
    onPointerMove: (event) => drag && setDrag({ ...drag, to: point(event) }),
    onPointerUp: () => {
      setDrag(null)
      if (box && box[2] - box[0] > 0.01 && box[3] - box[1] > 0.01) onMarked(box)
    },
    onPointerCancel: () => setDrag(null),
  }
  return (
    <div className={`frame${active ? ' frame-marking' : ''}`} {...handlers}>
      {children}
      {active && box && <Boxes items={[{ title: 'Marked item', level: 'marked', confidence: 0, box }]} />}
    </div>
  )
}
