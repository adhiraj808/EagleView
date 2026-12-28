import { useState } from 'react'
import { LEVELS, request, whenOf } from './api'

export function Remembered({ items, onChange }) {
  const [error, setError] = useState(null)

  async function forget(id) {
    setError(null)
    try {
      await request(`/api/items/${id}`, { method: 'DELETE' })
    } catch (problem) {
      setError(problem.message)
    }
    onChange()
  }

  return (
    <section className="page">
      <h1>Remembered items</h1>
      <p className="lead">
        Name an item once and EagleView recognises it in later photos. The more angles you save, the better it does.
      </p>
      {error && <p className="error">{error}</p>}
      {items.length === 0 ? (
        <p className="nothing">Nothing saved yet. Check a photo, then choose “Name it” next to an item.</p>
      ) : (
        <ul className="rows">
          {items.map((item) => (
            <li key={item.id}>
              <div className="views">
                {item.views.slice(-4).map((view) => (
                  <img key={view} src={`/api/pictures/views/${view}`} alt="" loading="lazy" />
                ))}
              </div>
              <div className="row-text">
                <strong>{item.name}</strong>
                <span className={`tag tag-${item.verdict}`}>{LEVELS[item.verdict].tag}</span>
                <span>
                  {item.views.length} {item.views.length === 1 ? 'angle' : 'angles'} saved.{' '}
                  {item.times_seen > 0
                    ? `Recognised ${item.times_seen} ${item.times_seen === 1 ? 'time' : 'times'}, last on ${whenOf(item.last_seen)}.`
                    : 'Not seen again yet.'}
                </span>
              </div>
              <ConfirmButton label="Forget" question="Forget this item?" onConfirm={() => forget(item.id)} />
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export function History({ scans, onChange }) {
  const [error, setError] = useState(null)

  async function clear() {
    setError(null)
    try {
      await request('/api/scans', { method: 'DELETE' })
    } catch (problem) {
      setError(problem.message)
    }
    onChange()
  }

  return (
    <section className="page">
      <div className="page-head">
        <h1>History</h1>
        {scans.length > 0 && (
          <ConfirmButton label="Clear history" question="Clear every past check?" onConfirm={clear} />
        )}
      </div>
      <p className="lead">The last 200 photos you checked. Small previews are kept on this computer only.</p>
      {error && <p className="error">{error}</p>}
      {scans.length === 0 ? (
        <p className="nothing">No photos checked yet.</p>
      ) : (
        <ul className="rows">
          {scans.map((scan) => (
            <li key={scan.id}>
              <div className="views">
                <img src={`/api/pictures/scans/${scan.id}`} alt="" loading="lazy" />
              </div>
              <div className="row-text">
                <strong>{scan.summary}</strong>
                <span className={`tag tag-${scan.verdict}`}>{LEVELS[scan.verdict].tag}</span>
                <span>
                  {scan.file_name}, {whenOf(scan.created)}
                </span>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

function ConfirmButton({ label, question, onConfirm }) {
  const [asking, setAsking] = useState(false)
  if (!asking) {
    return (
      <button type="button" className="button button-small" onClick={() => setAsking(true)}>
        {label}
      </button>
    )
  }
  return (
    <div className="confirm">
      <span>{question}</span>
      <button
        type="button"
        className="button button-small button-danger"
        onClick={() => {
          setAsking(false)
          onConfirm()
        }}
      >
        {label}
      </button>
      <button type="button" className="button button-small" onClick={() => setAsking(false)}>
        Keep
      </button>
    </div>
  )
}
