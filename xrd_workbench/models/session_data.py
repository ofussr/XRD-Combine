"""Lossless optional data owned by a project or a single tab."""
from dataclasses import dataclass, field
from copy import deepcopy


EXTRA_KEYS = ('extensions', 'required_features', 'results', 'references')


def extras(record):
    return {key: deepcopy(record[key]) for key in EXTRA_KEYS if key in record}


def dependencies(record):
    """Only public references participate. Opaque JSON is never interpreted."""
    for ref in record.get('references', ()):
        yield ref['uid']
    for result in record.get('results', ()):
        for ref in result.get('references', ()):
            yield ref['uid']
    if record.get('parent_uid'):
        yield record['parent_uid']
    yield from record.get('assignments', ())


@dataclass
class SessionData:
    fields: dict = field(default_factory=dict)
    document_fields: dict = field(default_factory=dict)
    retained: dict = field(default_factory=dict)
    order: list = field(default_factory=list)

    def dependencies(self, tabs):
        for record in (self.fields, *self.document_fields.values(), *self.retained.values()):
            yield from dependencies(record)
        for instance in tabs:
            yield from dependencies(instance.session_fields)
            yield from dependencies(instance.file_fields)
            if instance.opaque is not None:
                yield from dependencies(instance.opaque)
