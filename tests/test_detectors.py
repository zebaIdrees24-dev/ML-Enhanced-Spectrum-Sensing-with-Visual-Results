from lpc_sensing.detectors import lanczos_pc, mme, principal_component
from lpc_sensing.signals import generate_iq


def test_detectors_return_finite_positive_statistics():
    iq = generate_iq(1000, -5, seed=1)
    for detector, kwargs in ((mme, {"smoothing": 4}), (principal_component, {"smoothing": 4, "components": 2}), (lanczos_pc, {"smoothing": 6, "components": 2})):
        result = detector(iq, **kwargs)
        assert result.statistic > 0
        assert result.elapsed_ms >= 0


def test_lpc_and_pc_statistics_are_comparable():
    iq = generate_iq(2000, -10, seed=2)
    pc = principal_component(iq, smoothing=6, components=2).statistic
    lpc = lanczos_pc(iq, smoothing=6, components=2).statistic
    assert abs(pc - lpc) / pc < 1e-6

