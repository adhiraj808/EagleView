import { nameOf, percent } from './api'

/** Detection outlines, positioned over a photo or video that fills the same parent. */
export default function Boxes({ items, active, onPick }) {
  return items.map((item, index) => {
    if (!item.box) return null
    const [x1, y1, x2, y2] = item.box
    const style = {
      left: percentage(x1),
      top: percentage(y1),
      width: percentage(x2 - x1),
      height: percentage(y2 - y1),
    }
    const label = item.confidence > 0 ? `${nameOf(item)} ${percent(item.confidence)}` : nameOf(item)
    const classes = `box box-${item.level}${active === index ? ' box-active' : ''}${y1 < 0.07 ? ' box-low' : ''}`
    return onPick ? (
      <button key={index} type="button" className={classes} style={style} onClick={() => onPick(index)}>
        <span>{label}</span>
      </button>
    ) : (
      <div key={index} className={classes} style={style}>
        <span>{label}</span>
      </div>
    )
  })
}

const percentage = (value) => `${value * 100}%`
