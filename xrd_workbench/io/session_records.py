"""Schema 8 record envelopes. Opaque data never enters the typed model codec."""
import math

from .session_codec import SessionFormatError
from ..models.project import SCAN, CIF, CELL_PHASE, POLE_DATA, RSM_DATA, WORKSPACES
from ..models.session_data import EXTRA_KEYS, dependencies

DOCUMENT_KINDS = {SCAN, CIF, CELL_PHASE, POLE_DATA, RSM_DATA}
TAB_KEYS = {'id', 'kind', 'assignments', 'state', 'viewer_items', 'analysis',
            'radiation', 'working_scans'}
SUPPORTED_FEATURES = frozenset({'session.records.v1', 'session.extensions.v1', 'pdcif.v1'})


class NewerVersionRequired(SessionFormatError):
    def __init__(self, feature):
        self.feature = feature
        super().__init__(f'A newer version of XRD Combine is required for {feature}')


def native_document(record):
    # A vendor using a new container may supply a standard scan for viewing
    # without claiming to have a replayable scan import recipe.
    return record['kind'] in DOCUMENT_KINDS and not (
        record['kind'] == SCAN and 'recipe' not in record and 'source_format' in record
        and 'data' in record)


def _identifier(value):
    return isinstance(value, str) and 0 < len(value) <= 256 and bool(value.strip())


def _version(record):
    if type(record.get('version')) is not int or record['version'] < 1:
        raise SessionFormatError('Missing or invalid record version')


def _check_features(record):
    required = record.get('required_features', [])
    if (not isinstance(required, list) or not all(map(_identifier, required))
            or len(required) != len(set(required))):
        raise SessionFormatError('Invalid required_features')
    unsupported = set(required) - SUPPORTED_FEATURES
    if unsupported:
        raise NewerVersionRequired(', '.join(sorted(unsupported)))
    extensions = record.get('extensions', {})
    if not isinstance(extensions, dict):
        raise SessionFormatError('Invalid extensions')
    for name, block in extensions.items():
        if not _identifier(name) or not isinstance(block, dict) or 'data' not in block:
            raise SessionFormatError('Invalid extension')
        _version(block)
        if 'required_features' in block:
            _check_features(block)


def _references(record, ids):
    refs = record.get('references', [])
    if not isinstance(refs, list):
        raise SessionFormatError('Expected a list of source references')
    for ref in refs:
        if (not isinstance(ref, dict) or not _identifier(ref.get('role'))
                or not _identifier(ref.get('uid')) or ref['uid'] not in ids):
            raise SessionFormatError('Invalid or missing referenced source')


def _typed(record, key='id'):
    if not isinstance(record, dict) or not _identifier(record.get(key)) or not _identifier(record.get('kind')):
        raise SessionFormatError('Missing record type or identity')
    _version(record)


def _extras(record, ids):
    _check_features(record)
    _references(record, ids)
    results = record.get('results', [])
    if not isinstance(results, list):
        raise SessionFormatError('Invalid saved results')
    seen = set()
    for result in results:
        _typed(result)
        if 'data' not in result or result['id'] in seen:
            raise SessionFormatError('Invalid or duplicate result')
        seen.add(result['id'])
        _check_features(result)
        _references(result, ids)


def validate_envelopes(data, validate_source):
    """Check all public IDs and references before reading any source files."""
    _check_features(data)
    if not _identifier(data.get('application_version')):
        raise SessionFormatError('Missing application version')
    documents = data.get('documents')
    if not isinstance(documents, list):
        raise SessionFormatError('Missing document list')
    ids = set()
    for doc in documents:
        _typed(doc, 'uid')
        if doc['uid'] in ids:
            raise SessionFormatError('Duplicate document identity')
        ids.add(doc['uid'])
    _extras(data, ids)
    for doc in documents:
        _extras(doc, ids)
        if 'source_format' in doc and not _identifier(doc['source_format']):
            raise SessionFormatError('Invalid source format')
        if native_document(doc):
            if doc['version'] != 1:
                raise NewerVersionRequired(f"{doc['kind']} v{doc['version']}")
        else:
            if 'data' not in doc or (doc.get('parent_uid') is not None and doc['parent_uid'] not in ids):
                raise SessionFormatError('Invalid retained source')
            if doc.get('source') is not None:
                validate_source(doc['source'])
    for tab in data['tabs']:
        _typed(tab)
        _extras(tab, ids)
        if 'tab_file' in tab:
            if not isinstance(tab['tab_file'], dict) or set(tab['tab_file']) - set(EXTRA_KEYS):
                raise SessionFormatError('Invalid tab file metadata')
            _extras(tab['tab_file'], ids)
        if tab['kind'] in WORKSPACES:
            if tab['version'] != 1:
                raise NewerVersionRequired(f"{tab['kind']} v{tab['version']}")
            keys = set(tab) - {*EXTRA_KEYS, 'version', 'tab_file'}
            if tab['kind'] == 'rietveld' and tab.get('data') == {}:
                keys.remove('data')
            if keys != TAB_KEYS:
                raise SessionFormatError('Invalid workspace instance')
        elif ('data' not in tab or not isinstance(tab.get('assignments', []), list)
              or any(uid not in ids for uid in dependencies(tab))):
            raise SessionFormatError('Invalid retained tab or source reference')


def display_curves(record):
    """Yield only understood saved curve representations with explicit units."""
    curves = record.get('curves', [])
    if not isinstance(curves, list):
        return
    for curve in [record.get('representation'), *curves]:
        if (not isinstance(curve, dict) or curve.get('kind') != 'scan'
                or type(curve.get('version')) is not int or curve['version'] != 1):
            continue
        if not all(_identifier(curve.get(k)) for k in ('axis', 'x_unit', 'y_unit')):
            continue
        x, y = curve.get('x'), curve.get('y')
        if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y) or len(x) < 2:
            continue
        try:
            if all(type(v) in (float, int) and math.isfinite(v) for row in (x, y) for v in row):
                yield curve
        except OverflowError:
            continue
