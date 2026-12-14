"""Presentation of the optional numerical diagnostics in Rietveld results."""
from ..localization import localised as tr


def diagnostic_lines(data):
    diag = data.get("diagnostics", {})
    if not diag:
        return [], []
    rows, alerts = [], []
    labels = {
        "unchanged": tr("No distinct start", "Pas de départ distinct", "Нет отличающегося старта"),
        "no_solution": tr("No accepted composition", "Composition non validée", "Нет принятого состава"),
        "linear_only": tr("Only linear parameters", "Paramètres linéaires seuls", "Только линейные параметры"),
        "external_background": tr("Viewer background uses the full scan", "Fond calculé sur tout le profil",
                                  "Фон из просмотра рассчитан по всему скану"),
        "too_short": tr("Too few control points", "Trop peu de points de contrôle", "Мало контрольных точек"),
        "incomplete_restarts": tr("Some starts were unusable", "Certains départs sont inutilisables",
                                  "Не все начальные приближения дали пригодное решение"),
        "unstable_fractions": tr("Fractions differ by over 1 percentage point",
                                 "Écart supérieur à un point de pourcentage",
                                 "Разброс долей превышает 1 процентный пункт"),
        "lower_objective": tr("Another start lowered the objective by over 1%",
                              "Un autre départ a réduit le critère de plus de 1 %",
                              "Другой старт снизил целевую функцию более чем на 1 %"),
        "control_failed": tr("Control fit failed", "Échec de l’ajustement de contrôle",
                             "Контрольное уточнение не удалось"),
        "control_worse": tr("Training improved but prediction worsened", "Amélioration limitée aux points ajustés",
                            "На контрольных участках Rwp вырос при улучшении подгонки"),
    }
    res = diag.get("residual", {})
    if res.get("lag1") is not None:
        rows.append(tr("Weighted residuals", "Résidus pondérés", "Взвешенные остатки") +
                    f"    d = {res['dw']:.3f}    r(1) = {res['lag1']:.3f}    N = {res['pairs']}")
    if res.get("structured"):
        alerts.append(tr("Adjacent residuals are correlated. Uncertainties may be misleading.",
                         "Résidus voisins corrélés. Incertitudes à interpréter avec prudence.",
                         "Соседние остатки связаны. Оценки неопределённости могут быть искажены."))
    if data.get("fraction_esd") and len(data["fraction_esd"]) > 1:
        rows.append(tr("Fraction uncertainties assume the selected model. Systematic errors are excluded.",
                       "Les incertitudes des fractions dépendent du modèle et excluent les erreurs systématiques.",
                       "Неопределённости долей рассчитаны для выбранной модели. Систематические ошибки в них не учтены."))
    if data.get("at_bounds") and data.get("fractions"):
        rows.append(tr("Bounds active. Fraction uncertainties withheld.",
                       "Limites atteintes. Incertitudes des fractions indisponibles.",
                       "Достигнута граница. Неопределённости долей не приводятся."))
    check = diag.get("stability")
    if check:
        rows.append(tr("Stability check", "Contrôle de stabilité", "Проверка устойчивости"))
        if "skipped" in check:
            rows.append(labels[check["skipped"]])
        else:
            alerts.extend(labels[k] for k in check["flags"])
            for i, row in enumerate(check["restarts"], 1):
                prefix = tr("Start", "Départ", "Старт")+f" {i}    "
                if row["ok"]:
                    rows.append(prefix + f"Rwp {row['rwp']:.3%}    " +
                                "    ".join(f"p{j} {v:.3%}" for j, v in enumerate(row["fractions"])))
                else:
                    reason = row.get("reason")
                    text = tr("Rejected", "Rejeté", "Отклонён")
                    if reason:
                        text += " — " + labels.get(reason, reason)
                    rows.append(prefix + text)
                if row.get("at_bounds"):
                    rows.append("    "+tr("At limit", "À la limite", "На границе")+" — "+", ".join(row["at_bounds"]))
            if check.get("spread") is not None:
                rows.append(tr("Range, percentage points", "Étendue en points de pourcentage",
                               "Размах долей, процентные пункты")+"    "+
                            "    ".join(f"p{j} {100*v:.4g}" for j, v in enumerate(check["spread"])))
            c = check["control"]
            if "skipped" in c:
                rows.append(labels[c["skipped"]])
            elif "control_failed" in check["flags"]:
                for key in ("simple", "full"):
                    if c.get(key, {}).get("reason"):
                        rows.append(c[key]["reason"])
            elif c.get("full", {}).get("ok"):
                rows.append(tr("Held-out points", "Points de contrôle", "Контрольные точки")+f"    {c['points']}")
                added = [k for k in check["variables"] if k not in check["simpler"]]
                rows.append(tr("Added", "Ajout", "Добавлены")+"    "+", ".join(added))
                for key, label in (("train", tr("Fit", "Ajustement", "Подгонка")),
                                   ("held", tr("Prediction", "Prédiction", "Прогноз"))):
                    rows.append(f"{label}    Rwp {c['simple'][key]:.3%} → {c['full'][key]:.3%}")
                if c["simple"]["at_bounds"] or c["full"]["at_bounds"]:
                    rows.append(tr("Control fit at limit", "Contrôle à la limite", "В контрольном расчёте достигнута граница"))
                rows.append(tr("One split of this scan.", "Une partition de ce profil.",
                               "Одно разбиение скана."))
            rows.append(tr("Original fit retained. Agreement between starts cannot verify composition.",
                           "Ajustement initial conservé. Des résultats stables ne valident pas la composition.",
                           "Сохранён основной результат. Совпадение расчётов не подтверждает правильность состава."))
    if diag.get("phases"):
        rows.append(tr("Mass balance before absorption correction", "Bilan avant correction d’absorption",
                       "Расчёт долей до поправки на поглощение"))
        for j, p in enumerate(diag["phases"]):
            rows.append(f"p{j}   S = {p['scale']:.6g}   ZM = {p['mass']:.7g} u   V = {p['volume']:.7g} Å^3"
                        f"   S·ZM·V = {p['product']:.7g}")
    return rows, alerts
