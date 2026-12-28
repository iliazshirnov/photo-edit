# photo-edit — скрипты обработки портрета

Небольшие Python-скрипты для ретуши и компоновки портретных фото (Pillow):
- `final.py`, `montage.py` — финальная сборка и коллажи
- `retouch3.py`, `retouch4.py` — ретушь (кожа, контраст, цвет)
- `strip.py`, `sym8.py` — полосы/симметрия

## Примеры

| До | После |
|---|---|
| `portrait-original.jpg` | `portrait-final.jpg` |
| `portrait-before-after.jpg` | `portrait-symmetric-before-after.jpg` |

## Запуск

```bash
python -m pip install pillow
python retouch4.py
```

## Лицензия

MIT
