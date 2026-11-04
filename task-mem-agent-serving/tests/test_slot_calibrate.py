import pytest
from agentserve.slot_calibrate import parse_conditions


def test_high_concurrency_conditions_allow_more_admissions_than_slots():
    assert parse_conditions('8:16,16:12', 24) == [('S8K16', 8, 16), ('S16K12', 16, 12)]


@pytest.mark.parametrize('value,n', [('8:16',8), ('8:8,8:8',24), ('0:8',24), ('8:0',24), ('8:8',0)])
def test_conditions_reject_unobservable_or_ambiguous_runs(value, n):
    with pytest.raises(ValueError):
        parse_conditions(value, n)


def test_tool_delay_rejects_invalid_values():
    import argparse
    from agentserve.slot_calibrate import nonnegative_delay
    assert nonnegative_delay('5') == 5.0
    for value in ['-1', 'nan', 'inf', '-inf']:
        with pytest.raises(argparse.ArgumentTypeError):
            nonnegative_delay(value)


def test_idle_proxy_clips_window_and_weights_elapsed_time():
    from agentserve.supplement_report import idle_fraction
    samples=[{'epoch':0,'slots':[]},{'epoch':2,'slots':[{'is_processing':True}]},{'epoch':10,'slots':[]}]
    assert idle_fraction(samples,1,6) == pytest.approx(1/5)
    assert idle_fraction(samples,11,12) is None
