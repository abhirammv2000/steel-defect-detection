import numpy as np

from ops.drift import ALERT, DriftMonitor, build_reference, compare, image_stats, perturb, psi


def _images(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = rng.integers(60, 140)
        img = np.clip(rng.normal(base, 25, size=(64, 400, 3)), 0, 255).astype(np.uint8)
        out.append(img)
    return out


def test_psi_is_zero_for_the_same_distribution_and_grows_with_shift():
    assert psi([0.1] * 10, [0.1] * 10) == 0
    small = psi([0.1] * 10, [0.12, 0.08] * 5)
    big = psi([0.1] * 10, [0.5, 0.5] + [0] * 8)
    assert 0 < small < 0.1 < ALERT < big


def test_same_kind_of_images_do_not_alert():
    reference = build_reference([image_stats(i) for i in _images(300, seed=0)])
    result = compare(reference, [image_stats(i) for i in _images(200, seed=1)])
    assert not result["drift"], result


def test_a_darker_camera_alerts_on_brightness():
    reference = build_reference([image_stats(i) for i in _images(300, seed=0)])
    dark = [image_stats(perturb(i, "dark")) for i in _images(200, seed=1)]
    result = compare(reference, dark)
    assert result["drift"]
    assert result["brightness"]["psi"] > ALERT
    assert result["brightness"]["mean"] < result["brightness"]["reference_mean"]


def test_a_blurred_lens_alerts_on_sharpness():
    reference = build_reference([image_stats(i) for i in _images(300, seed=0)])
    blurred = [image_stats(perturb(i, "blur")) for i in _images(200, seed=1)]
    assert compare(reference, blurred)["sharpness"]["psi"] > ALERT


def test_the_monitor_waits_for_enough_images_and_tracks_the_defect_rate():
    reference = build_reference([image_stats(i) for i in _images(300)])
    monitor = DriftMonitor(reference, window=100, min_images=10)
    imgs = _images(10, seed=2)
    for i, img in enumerate(imgs[:9]):
        monitor.add(image_stats(img), defect_present=i % 3 == 0)
    assert monitor.report() is None
    monitor.add(image_stats(imgs[9]), defect_present=False)
    report = monitor.report()
    assert report["images"] == 10
    assert report["defect_rate"] == 0.3


def test_by_default_the_monitor_waits_for_a_full_window():
    monitor = DriftMonitor(build_reference([image_stats(i) for i in _images(50)]), window=20)
    for img in _images(19, seed=3):
        monitor.add(image_stats(img), defect_present=False)
    assert monitor.report() is None
    monitor.add(image_stats(_images(1, seed=4)[0]), defect_present=False)
    assert monitor.report()["images"] == 20
