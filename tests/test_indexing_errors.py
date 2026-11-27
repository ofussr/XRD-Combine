"""Expected numerical rejection must not conceal an unexpected search error."""

from unittest.mock import patch

import numpy as np
import pytest
from spglib import SpglibError

from xrd_workbench.indexing import indexing_boultif_louer as bl, indexing_visser as visser
from xrd_workbench.indexing.lattice import ReflectionLimitError, lattice_lines
from xrd_workbench.indexing.models import IndexingCancelled, IndexingError, IndexingRequest, Peak
from xrd_workbench.indexing.service import run_indexing
from indexing_fixtures import NIST_SI_ANGLES, NIST_SI_WAVELENGTH


def request(method):
    settings = (bl.BoultifLouerSettings(systems=('cubic',), min_cell_length=5.3,
                                      max_cell_length=5.5) if method == 'boultif_louer'
                else visser.VisserSettings())
    return IndexingRequest(tuple(Peak(x, uncertainty=.002) for x in NIST_SI_ANGLES),
                           method, wavelength=NIST_SI_WAVELENGTH, settings=settings)


@pytest.mark.parametrize('refined', [False, True])
@pytest.mark.parametrize('error', [RuntimeError('unexpected reduction error'),
                                 ValueError('unexpected programming error'),
                                 IndexingError('unexpected_code'), IndexingCancelled()])
def test_boultif_reduction_does_not_silently_discard_unexpected_errors(refined, error):
    real_reduce = bl.reduced_direct
    calls = 0
    def failing(metric):
        nonlocal calls
        calls += 1
        if calls == (2 if refined else 1):
            raise error
        return real_reduce(metric)
    with patch.object(bl, 'reduced_direct', failing), pytest.raises(type(error)) as caught:
        run_indexing(request('boultif_louer'))
    assert caught.value is error


@pytest.mark.parametrize('error', [np.linalg.LinAlgError('singular'),
                                 IndexingError('reduction_failed'), SpglibError('reduction failed')])
@pytest.mark.parametrize('refined', [False, True])
def test_boultif_expected_reduction_failure_does_not_abort_other_candidates(error, refined):
    real_reduce = bl.reduced_direct
    real_points = bl.BoultifLouerIndexer._leaf_points
    calls = 0
    def trial_points(indexer, *args, **kwargs):
        # Two trials of the same lattice: a numerical failure of the first
        # must leave the second available for refinement and review.
        for parameters in real_points(indexer, *args, **kwargs):
            yield parameters
            yield parameters
    def failing_once(metric):
        nonlocal calls
        calls += 1
        if calls == (2 if refined else 1):
            raise error
        return real_reduce(metric)
    with patch.object(bl, 'reduced_direct', failing_once), \
            patch.object(bl.BoultifLouerIndexer, '_leaf_points', trial_points):
        result = run_indexing(request('boultif_louer'))
    assert calls > (2 if refined else 1)
    assert result.candidates
    assert len(result.candidates[0].indexed_lines) == len(NIST_SI_ANGLES)


@pytest.mark.parametrize('point', ['conventional_cell', '_refine_system', 'reduced_direct'])
@pytest.mark.parametrize('error', [RuntimeError('unexpected refinement error'),
                                 ValueError('unexpected programming error'),
                                 IndexingError('unexpected_code'), IndexingCancelled()])
def test_visser_unexpected_error_reaches_caller(point, error):
    indexer = visser.VisserIndexer()
    indexer._relative = .001
    data = indexer._prepare(tuple(Peak(x, uncertainty=.002) for x in NIST_SI_ANGLES),
                            'two_theta', NIST_SI_WAVELENGTH)
    with patch.object(visser, point, side_effect=error), pytest.raises(type(error)) as caught:
        indexer._finish(np.eye(3) / 5.431144**2, frozenset(), data, data)
    assert caught.value is error


@pytest.mark.parametrize('error', [np.linalg.LinAlgError('singular'),
                                 IndexingError('reduction_failed'), SpglibError('reduction failed'),
                                 ReflectionLimitError('cell too large')])
def test_visser_expected_candidate_rejection_is_retained(error):
    indexer = visser.VisserIndexer()
    indexer._relative = .001
    data = indexer._prepare(tuple(Peak(x) for x in NIST_SI_ANGLES),
                            'two_theta', NIST_SI_WAVELENGTH)
    with patch.object(visser, 'lattice_lines', side_effect=error):
        assert indexer._finish(np.eye(3) / 5.431144**2, frozenset(), data, data) is None


@pytest.mark.parametrize('method,engine', [('boultif_louer', bl.BoultifLouerIndexer),
                                        ('visser', visser.VisserIndexer)])
def test_search_value_error_is_not_mislabelled_invalid_settings(method, engine):
    error = ValueError('unexpected calculation failure')
    with patch.object(engine, 'index', side_effect=error), pytest.raises(ValueError) as caught:
        run_indexing(request(method))
    assert caught.value is error


def test_reflection_limit_has_a_specific_exception():
    with pytest.raises(ReflectionLimitError):
        lattice_lines(np.eye(3) / 10000, 10)
