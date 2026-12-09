# Author: Vito Foderà
# Created: 2026-12-09

"""Tests of the comparison of collinear magnetic moments in the interface analyses."""

from types import SimpleNamespace

import pytest

from triboworkflow.workflows.interface import magnetization


def test_read_moments_by_record_label():
    measured = SimpleNamespace(label='measured', results={'output': {
        'total_magnetization': -2.0, 'absolute_magnetization': 5.0}})
    legacy = SimpleNamespace(label='legacy', results={'output': {'energy': -100}})
    empty = SimpleNamespace(label='empty', results=None)
    assert magnetization.by_label([measured, legacy, empty]) == {
        'measured': (-2.0, 5.0), 'legacy': (None, None), 'empty': (None, None)}


@pytest.mark.parametrize('first, second', [
    ((-8, 10), (8, 10)),    # reversal of the total
    ((0.1, 0.1), (0.6, 0.6)),  # difference of exactly 0.5 Bohr magnetons
    ((18, 18), (20, 20)),   # difference of exactly 10% of the larger moment
])
def test_moments_within_either_tolerance_do_not_warn(first, second):
    assert magnetization.spread_problems({'a': first, 'b': second}) == []


def test_spread_compares_total_and_absolute_and_ignores_missing_moments():
    values = {'a': (-2, 20), 'b': (12, 14), 'unknown': (None, None)}
    assert magnetization.spread_problems(values) == [
        '|total| magnetization from 2.00 (a) to 12.00 (b)',
        'absolute magnetization from 14.00 (b) to 20.00 (a)',
    ]
    assert magnetization.spread_problems({'a': values['a'], 'unknown': values['unknown']}) == []


def test_interface_moments_are_compared_with_the_sum_of_the_slab_magnitudes():
    values = {'parallel': (-8, 12), 'low': (2, 8), 'bot_slab': (-5, 7), 'top_slab': (3, 5)}
    assert magnetization.interface_problems(values, ['parallel']) == []
    assert magnetization.slabs_problems('low', values['low'], (-5, 7), (3, 5)) == [
        '|total| magnetization of low 2.00, of the slabs 5.00 + 3.00 = 8.00',
        'absolute magnetization of low 8.00, of the slabs 7.00 + 5.00 = 12.00',
    ]
    assert magnetization.slabs_problems('low', values['low'], (-5, 7), (None, None)) == []


def test_magnetization_table_distinguishes_zero_from_a_missing_value():
    assert magnetization.table_lines({'old': (None, None)}) == []
    table = magnetization.table_lines({'zero': (0, 0), 'partial': (None, 5)}, ['different states'])
    assert [line.split() for line in table[-3:-1]] == [
        ['#', 'zero', '0.00', '0.00'],
        ['#', 'partial', 'nan', '5.00'],
    ]
    assert table[-1] == '# Warning: different states'
    warning = magnetization.warning('system', 'pes', ['different states'])
    assert warning.startswith('system/pes:')
    assert 'different states, in Bohr magnetons per cell' in warning
