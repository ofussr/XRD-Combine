"""Report partially readable measurement files without discarding good ranges."""

from ..cif_document import cif_issue_messages
from ..io.session_records import NewerVersionRequired
from ..localization import data_error_text, localised
from PySide6.QtWidgets import QMessageBox


def import_error_text(error):
    if isinstance(error, NewerVersionRequired):
        return localised(
            f"A newer version of XRD Combine is required for {error.feature}.",
            f"Il faut une version plus récente de XRD Combine pour {error.feature}.",
            f"Для работы с {error.feature} нужна более новая версия XRD Combine.")
    cause = error if getattr(error, 'code', None) else error.__cause__
    if getattr(cause, 'code', None) == 'source_changed':
        name = cause.context['source_name']
        return localised(
            f"Source {name} changed during import. Retry after the file has finished updating.",
            f"La source {name} a changé pendant l’import. Réessayez une fois sa mise à jour terminée.",
            f"Файл {name} изменился во время импорта. Повторите импорт после завершения его записи.",
        )
    if getattr(error, 'code', None) is not None:
        return data_error_text(error)
    return str(error)


def import_warning_messages(documents):
    grouped = {}
    for document in documents:
        metadata = getattr(document.payload, 'metadata', {})
        issues = metadata.get('import_issues', ())
        if issues:
            grouped.setdefault(document.source.name, set()).update(item['index'] for item in issues)
    messages = []
    for doc in documents:
        data = getattr(doc.payload, "metadata", {}).get("pdcif")
        if not data:
            continue
        if data.get("missing"):
            keys = ", ".join(sorted(set(data["missing"])))
            messages.append(localised(
                f"{doc.name} — unresolved phase references: {keys}.",
                f"{doc.name} — références de phase introuvables : {keys}.",
                f"{doc.name} — не найдены блоки фаз {keys}."))
        if data.get("omitted"):
            count = data["omitted"]
            messages.append(localised(
                f"{doc.name} — {count} points with missing coordinates or intensities omitted.",
                f"{doc.name} — {count} points sans coordonnées ou intensités écartés.",
                f"{doc.name} — пропущено точек без координат или интенсивности — {count}."))
        if data.get("repeated_ids"):
            text = localised("Repeated block identifiers. Check phase links for each series.",
                             "Identifiants répétés. Vérifiez les phases de chaque série.",
                             "В файле повторяются идентификаторы блоков. Проверьте фазы каждой серии.")
            if text not in messages:
                messages.append(text)
        for issue in data.get("phase_warnings", ()):
            if issue not in messages:
                messages.append(issue)
    for name, indices in grouped.items():
        numbers = ', '.join(map(str, sorted(indices)[:12]))
        if len(indices) > 12:
            numbers += ', …'
        messages.append(localised(
            f"{name}: skipped unreadable ranges: {numbers}.",
            f"{name} : plages illisibles ignorées : {numbers}.",
            f"{name}: пропущены нечитаемые диапазоны: {numbers}.",
        ))
    for document in documents:
        crystal = getattr(document.payload, 'crystal', None)
        issues = getattr(crystal, 'issues', ())
        if issues:
            messages.extend(cif_issue_messages(document.source.name, issues))
    return messages


def show_import_warnings(parent, documents):
    messages = import_warning_messages(documents)
    if messages:
        QMessageBox.warning(parent, localised('Import warning', 'Avertissement d’import', 'Предупреждение при импорте'),
                            '\n'.join(messages[:12]))
