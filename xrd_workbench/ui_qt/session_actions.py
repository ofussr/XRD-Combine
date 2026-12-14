"""Qt commands for portable project and workspace files."""
from pathlib import Path
import hashlib
import json

from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QFileDialog, QMessageBox

from ..application_resources import EXAMPLE_PROJECTS, example_project, is_example_path
from ..atom_styles import apply_session_colours, palette, custom_colours
from ..localization import get_language, set_language, localised, tr
from ..models.project import VIEWER, RIETVELD
from ..models.radiation import RadiationSettings
from ..io.session_codec import encode
from ..services.sessions import (PROJECT_EXTENSION, TAB_EXTENSION, SessionFormatError,
    SessionCancelled, write_session, load_session, merge_tab, read_manifest)
from .structure_preparation import StructurePreparation
from .import_messages import import_error_text


class SessionActions:
    def _workspace_results_signature(self, uid):
        """Fingerprint only results that would disappear with this workspace.

        Sources remain in Project data; presentation changes alone do not
        require a destructive-close prompt. Keep checkpoints outside session
        files and mark them only after successful saves or loads.
        """
        item = self.project.instance(uid)
        transforms = {}
        if item.kind == RIETVELD and (item.state.draft or item.state.background or item.state.peaks):
            transforms["refinement"] = item.state
        if item.kind == VIEWER:
            for key, plot in item.state.items.items():
                values = (plot.x_shift, plot.x_scale, plot.y_shift, plot.y_factor, plot.shift_omega)
                if values != (0., 1., 0., 1., True):
                    transforms[key] = values
        working = {key: (doc.payload.name, doc.payload.axis_name,
                        doc.payload.metadata.get('processing_steps', []))
                   for key, doc in item.overrides.items()}
        results = item.session_fields.get("results", [])
        if not (item.analysis.peaks or item.analysis.backgrounds or working or transforms or results):
            return None
        data = encode((item.analysis.peaks, item.analysis.backgrounds, working, transforms))
        data = [data, results]
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def _remember_workspace_results(self, uids):
        for uid in uids:
            self._saved_workspace_results[uid] = self._workspace_results_signature(uid)

    def add_session_actions(self, menu):
        for action in getattr(self, 'session_actions', {}).values():
            action.setShortcut(QKeySequence())
            action.deleteLater()
        self.session_actions = {}
        for key, method, shortcut in (
            ('open_project', self.open_project, 'Ctrl+O'),
            ('save_project', self.save_project, 'Ctrl+S'),
            ('save_project_as', self.save_project_as, 'Ctrl+Shift+S'),
            ('load_tab', self.load_tab, ''),
            ('save_tab', self.save_tab, ''),
            ('reset_tab', self.reset_tab, ''),
        ):
            action = QAction(tr('session.' + key), self)
            action.triggered.connect(lambda checked=False, callback=method: callback())
            if shortcut:
                action.setShortcut(shortcut)
            menu.addAction(action)
            self.session_actions[key] = action
        self.session_actions['reset_tab'].setEnabled(
            self.project.instance(self.current_workspace()).opaque is None)

    def add_example_actions(self, menu):
        examples = menu.addMenu(tr('session.examples'))
        refinement = examples.addMenu(tr('text.rietveld'))
        for key in EXAMPLE_PROJECTS:
            action = refinement.addAction(tr('session.example_' + key))
            action.triggered.connect(lambda checked=False, name=key: self.open_example(name))

    def _confirm_example(self):
        dialog = QMessageBox(self)
        dialog.setWindowTitle(tr('session.examples'))
        dialog.setText(tr('session.example_replace'))
        save = dialog.addButton(tr('session.save_project'), QMessageBox.ButtonRole.AcceptRole)
        discard = dialog.addButton(tr('session.example_discard'), QMessageBox.ButtonRole.DestructiveRole)
        cancel = dialog.addButton(tr('text.cancel'), QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        choice = dialog.clickedButton()
        return choice is discard or (choice is save and self.save_project())

    def open_example(self, key):
        path = example_project(key)
        if path is None:
            QMessageBox.warning(self, tr('session.load_error'), tr('session.example_missing'))
            return False
        return self._load_session(path, tab=False, example=key)

    def reset_tab(self):
        from ..services.workspace_reset import default_workspace
        workspace = self.current_workspace()
        instance = self.project.instance(workspace)
        if instance.opaque is not None:
            return False
        kind = instance.kind
        context = self.project.context(workspace)
        old_state, old_radiation = instance.state, instance.radiation
        old_page = self.pages[workspace]
        state = default_workspace(context, kind)
        instance.state, instance.radiation = state, RadiationSettings()
        try:
            page = self._make_workspace_page(workspace)
        except Exception:
            instance.state, instance.radiation = old_state, old_radiation
            raise
        index = self.sections.indexOf(old_page)
        blocked = self.sections.blockSignals(True)
        self.sections.removeTab(index)
        self.pages[workspace] = page
        self.sections.insertTab(index, page, tr(page.title_key))
        self.sections.tabBar().setTabData(index, workspace)
        self.sections.setCurrentIndex(index)
        self.sections.blockSignals(blocked)
        self._retire_workspace_page(old_page, kind)
        self._update_workspace_titles()
        self._workspace_changed(index)
        return True

    def _retire_workspace_page(self, old_page, kind):
        if kind == RIETVELD:
            old_page.shutdown()
        if kind == VIEWER:
            old_page.close_indexing()
            old_page.close_phase_calculations()
            old_page.analysis.unsubscribe(old_page._analysis_listener)
            for dialog in tuple(old_page._peak_table_dialogs.values()):
                dialog.close()
            substrate = getattr(old_page, '_substrate_dialog', None)
            if substrate is not None:
                substrate.close()
        # Stop page-owned delayed work before hiding the replaced widget.
        for timer in old_page.findChildren(QTimer):
            timer.stop()
        old_page.hide()
        # Keep retired workers owned by the window until deferred disposal.
        # Otherwise closing the window before the poll timer fires can leave
        # an orphan top-level page receiving later palette/style events.
        old_page.setParent(self)
        def busy():
            return (old_page._phase_thread_pool.activeThreadCount()
                    + old_page._analysis_thread_pool.activeThreadCount())
        if kind == VIEWER and busy():
            # Deleting QThreadPool waits for its workers. Retire asynchronously.
            timer = QTimer(self)
            def retire():
                if busy() == 0:
                    timer.stop()
                    old_page.deleteLater()
                    timer.deleteLater()
            timer.timeout.connect(retire)
            timer.start(50)
        else:
            old_page.deleteLater()

    def _session_filter(self, tab=False):
        return ('XRD Combine tab (*' + TAB_EXTENSION + ')' if tab else
                'XRD Combine project (*' + PROJECT_EXTENSION + ')')

    def _application_state(self):
        normal = self.normalGeometry() if self.isMaximized() else self.geometry()
        active = self.project.instance(self.current_workspace())
        return {'language': get_language(), 'theme': self.theme_controller.mode,
            'atom_palette': palette(),
            'atom_colours': custom_colours(), **({'workspace': active.kind} if active.opaque is None and active.kind != RIETVELD else {}),
            'window_size': [normal.width(), normal.height()], 'maximized': self.isMaximized(),
            'drawer_visible': self._drawer_visible,
            'panel_width': max(220, min(900, self._project_panel_width)),
            'tree_widths': [max(1, self.project_panel.tree.columnWidth(i)) for i in range(3)]}

    def save_project(self, path=None):
        return self._save_session(path or self._project_path, tab=False)

    def save_project_as(self, path=None):
        return self._save_session(path, tab=False)

    def save_tab(self, path=None):
        return self._save_session(path, tab=True)

    def _save_session(self, path, *, tab):
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, tr('session.save_tab' if tab else 'session.save_project'),
                self.sections.tabText(self.sections.currentIndex()) + TAB_EXTENSION if tab else str(self._project_path or 'project' + PROJECT_EXTENSION),
                self._session_filter(tab))
        if not path:
            return False
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(TAB_EXTENSION if tab else PROJECT_EXTENSION)
        try:
            if is_example_path(path):
                raise SessionFormatError(tr('session.example_readonly'))
            write_session(path, self.project, self.radiation_settings,
                scope=self.current_workspace() if tab else 'project',
                application=None if tab else self._application_state())
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, tr('text.save_error'), str(error))
            return False
        if not tab:
            self._project_path = path.resolve()
        self._remember_workspace_results([self.current_workspace()] if tab else self.project.instances)
        self.project_panel.show_status_message(tr('session.saved', path=str(path)))
        return True

    def open_project(self, path=None, *, resolver=None):
        return self._load_session(path, tab=False, resolver=resolver)

    def load_tab(self, path=None, *, resolver=None):
        return self._load_session(path, tab=True, resolver=resolver)

    def _load_session(self, path, *, tab, resolver=None, example=None):
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr('session.load_tab' if tab else 'session.open_project'),
                '', self._session_filter(tab))
        if not path:
            return False
        try:
            if example is None and (read_manifest(path)['scope'] == 'project') == tab:
                raise SessionFormatError(localised(
                    'Choose a single-tab file.' if tab else 'Choose a complete project file.',
                    'Choisissez un fichier de section.' if tab else 'Choisissez un projet complet.',
                    'Выберите файл отдельной вкладки.' if tab else 'Выберите файл всего проекта.'))
            if example is not None:
                # A missing input must never turn a tutorial into a partial project.
                loaded = load_session(path, self.file_service)
                if loaded.scope != 'project' or len(loaded.store.documents) != 3 or loaded.warnings:
                    raise SessionFormatError(tr('session.example_missing'))
                loaded.application = {}
                if (self.project.documents or self.project.session.retained or self._project_path
                        or any(item.opaque is not None for item in self.project.instances.values())):
                    if not self._confirm_example():
                        return False
            else:
                loaded = load_session(path, self.file_service, resolver=resolver or self._resolve_session_source)
            if tab:
                item = loaded.store.instance(loaded.store.active_instance)
                target = item.uid if item.opaque is not None else self._target_workspace(loaded.scope)
                loaded = merge_tab(self.project, loaded, target=target)
            self._install_session(loaded)
            if not tab:
                self._saved_workspace_results.clear()
            self._remember_workspace_results([target] if tab else self.project.instances)
        except SessionCancelled:
            return False
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, tr('session.load_error'), import_error_text(error))
            return False
        if not tab:
            self._project_path = None if example is not None or is_example_path(path) else Path(path).resolve()
        label = tr('session.example_' + example) if example is not None else str(path)
        self.project_panel.show_status_message(tr('session.loaded', path=label))
        if loaded.warnings:
            QMessageBox.warning(self, tr('session.source_warning'), '\n\n'.join(loaded.warnings[:12]))
        return True

    def _resolve_session_source(self, issue):
        dialog = QMessageBox(self)
        dialog.setWindowTitle(tr('session.source_warning'))
        message = {
            'missing': localised('Source file not found:', 'Fichier source introuvable :', 'Исходный файл не найден:'),
            'changed': localised('Source file has changed since saving:', 'Le fichier source a changé :', 'Исходный файл изменился после сохранения:'),
            'unreadable': localised('Could not read the source file:', 'Impossible de lire le fichier source :', 'Не удалось прочитать исходный файл:'),
        }[issue.reason]
        dialog.setText(message + '\n' + str(issue.path))
        if issue.reason == 'changed':
            dialog.setInformativeText(localised(
                'Loading the changed file resets source-dependent analysis, orientation and view limits.',
                'Le chargement du fichier modifié réinitialise les résultats, orientations et limites liés à cette source.',
                'При загрузке изменённого файла связанные результаты анализа, ориентация и границы просмотра будут сброшены.'))
        if issue.message:
            dialog.setDetailedText(issue.message)
        locate = dialog.addButton(localised('Locate file…', 'Localiser le fichier…', 'Указать файл…'), QMessageBox.ButtonRole.ActionRole)
        skip = dialog.addButton(localised('Skip source', 'Ignorer la source', 'Пропустить источник'), QMessageBox.ButtonRole.DestructiveRole)
        changed = dialog.addButton(localised('Use changed file', 'Utiliser le fichier modifié', 'Загрузить изменённый файл'), QMessageBox.ButtonRole.AcceptRole) if issue.reason == 'changed' else None
        cancel = dialog.addButton(tr('text.cancel'), QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is skip:
            return None
        if changed is not None and clicked is changed:
            return issue.path, True
        if clicked is locate:
            replacement, _ = QFileDialog.getOpenFileName(self, localised('Locate source file', 'Localiser le fichier source', 'Указать исходный файл'), str(issue.path.parent))
            if replacement:
                return Path(replacement)
            return self._resolve_session_source(issue)
        raise SessionCancelled()

    def _install_session(self, loaded):
        # Build replacement widgets before disposing of the old model/view pair.
        names = ('project', 'radiation_settings', 'structure_preparation', 'pages', 'sections',
            'project_panel', 'project_rail', 'expand_button', 'add_button', 'project_splitter', '_project_panel_width')
        previous = {name: getattr(self, name) for name in names}
        appearance = self._application_state()
        old_central = self.centralWidget()
        new_central = None
        self.setUpdatesEnabled(False)
        try:
            self._apply_session_appearance(loaded.application)
            self.project, self.radiation_settings = loaded.store, loaded.radiation
            # Keep workers idle until the replacement widgets are installed.
            # A failed restore must not leave jobs running for a discarded page.
            self.structure_preparation = StructurePreparation(self.project, self, defer_start=True)
            self.structure_preparation.busy_changed.connect(self.structure_loading_dialog.set_busy)
            self.structure_preparation.failed.connect(self._structure_preparation_failed)
            new_central = self._build_central_widget(install=False)
        except Exception:
            if self.structure_preparation is not previous['structure_preparation']:
                self.structure_preparation.close()
                self.structure_preparation.deleteLater()
            if new_central is not None:
                new_central.deleteLater()
            for name, value in previous.items():
                setattr(self, name, value)
            self._apply_session_appearance(appearance)
            raise
        finally:
            self.setUpdatesEnabled(True)
        previous['sections'].blockSignals(True)
        for uid, page in previous['pages'].items():
            self._retire_workspace_page(page, previous['project'].instance(uid).kind)
        previous['project'].unsubscribe(self._project_event)
        previous['project'].unsubscribe(previous['project_panel']._store_event)
        previous['structure_preparation'].close()
        previous['structure_preparation'].deleteLater()
        self.takeCentralWidget()
        self.setCentralWidget(new_central)
        old_central.deleteLater()
        self.project.subscribe(self._project_event)
        application = loaded.application
        self._last_workspaces = {}
        self._activate_workspace(self.project.active_instance)
        self._workspace_changed(self.sections.currentIndex())
        self._drawer_visible = application.get('drawer_visible', self._drawer_visible)
        self.project_panel.setVisible(self._drawer_visible)
        self.project_rail.setVisible(not self._drawer_visible)
        self._project_panel_width = application.get('panel_width', previous['_project_panel_width'])
        self.project_splitter.setSizes([self._project_panel_width, max(1, self.width() - self._project_panel_width)])
        for i, width in enumerate(application.get('tree_widths', appearance['tree_widths'])):
            self.project_panel.tree.setColumnWidth(i, width)
        if application:
            self.resize(*application.get('window_size', appearance['window_size']))
            self.showMaximized() if application.get('maximized', False) else self.showNormal()
        self.retranslate()
        for uid, page in self.pages.items():
            item = self.project.instance(uid)
            if item.kind == VIEWER and item.opaque is None:
                page.start_deferred_phase_jobs()
        self.structure_preparation.prepare_project()
        self.structure_loading_dialog.set_busy(self.structure_preparation.busy)

    def _apply_session_appearance(self, application):
        if not application:
            return
        set_language(application.get('language', get_language()), persist=False)
        self.theme_controller.set_mode(application.get('theme', self.theme_controller.mode), persist=False)
        apply_session_colours(application.get('atom_palette', palette()), application.get('atom_colours', custom_colours()))
