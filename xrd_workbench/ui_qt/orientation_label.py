"""Shared view caption. The selected indices never change the actual view."""
from html import escape

from ..localization import localised, get_language
from ..services.orientation import view_normal
from ..services.pole_figure import format_hkl


def view_caption(crystal, rotation, *, explicit=None, tool=False, name=''):
    prefix = escape(name) + ' — ' if name else ''
    label = localised('View normal to', 'Vue normale à', 'Вид по нормали к')
    deviation = ''
    if explicit is None:
        explicit, angle = view_normal(crystal, rotation)
        if angle > 1e-10:
            label += ' ≈'
        value = f'{angle:.2f}' if angle >= .005 or angle <= 1e-10 else f'{angle:.3g}'
        if get_language() in ('ru', 'fr'):
            value = value.replace('.', ',')
        deviation = ', ' + localised('deviation', 'écart', 'отклонение') + ' ' + value + '°'
    indices = format_hkl(explicit)
    if tool:
        indices = f'<span style="color:#168843">{indices}</span>'
    return f'{prefix}{label} <b>{indices}</b>{deviation}'
