
"""
MWM-C-06 实际推理验证。

使用正式训练权重与正式校准产物，
验证 Gaussian 和 Conformal 推理结果。

不训练模型，不修改任何实验产物。
"""

from packages.world_model.inference import (
    WorldModelService,
)


def main():

    service = WorldModelService(
        checkpoint_path=(
            "artifacts/mwm-u-v01/best.pt"
        ),
        data_root=(
            "artifacts/msp-v01"
        ),
        calibration_path=(
            "artifacts/mwm-c-v01/calibration.json"
        ),
        device="cpu",
    )

    patients = service.list_patients()

    patient = next(
        item
        for item in patients
        if item["visits"] >= 6
    )

    patient_id = patient["patient_id"]

    print("=" * 65)
    print("MWM-C CALIBRATED INFERENCE")
    print("=" * 65)

    print("Patient:", patient_id)

    params = {
        "patient_id": patient_id,
        "start_index": 0,
        "horizon": 5,
        "mode": "replay",
    }

    gaussian = service.simulate(
        **params,
        interval_method="gaussian",
    )

    conformal = service.simulate(
        **params,
        interval_method="conformal",
    )

    assert gaussian["calibrated"] is False

    assert conformal["calibrated"] is True

    assert conformal["calibration_available"]

    assert gaussian["initial_latent"] == (
        conformal["initial_latent"]
    )

    for raw, calibrated in zip(
        gaussian["predictions"],
        conformal["predictions"],
        strict=True,
    ):

        assert raw["day"] == calibrated["day"]

        assert raw["features"] == (
            calibrated["features"]
        )

        assert raw["latent"] == (
            calibrated["latent"]
        )

        for result in (raw, calibrated):

            for feature, point in (
                result["features"].items()
            ):

                p80 = result["intervals"]["80"][feature]

                p90 = result["intervals"]["90"][feature]

                p95 = result["intervals"]["95"][feature]

                assert (
                    p95["lower"]
                    <= p90["lower"]
                    <= p80["lower"]
                    <= point
                    <= p80["upper"]
                    <= p90["upper"]
                    <= p95["upper"]
                )

    print("Checkpoint Binding: PASSED")

    print("Point Prediction Equality: PASSED")

    print("Latent State Equality: PASSED")

    print("Nested Intervals: PASSED")

    print("\nAFP 90% Prediction Intervals")

    for raw, calibrated in zip(
        gaussian["predictions"],
        conformal["predictions"],
        strict=True,
    ):

        g = raw["intervals"]["90"]["afp"]

        c = calibrated["intervals"]["90"]["afp"]

        print(
            f"T+{raw['step']} | "
            f"Point={raw['features']['afp']:.4f} | "
            f"Gaussian=[{g['lower']:.4f}, "
            f"{g['upper']:.4f}] | "
            f"Conformal=[{c['lower']:.4f}, "
            f"{c['upper']:.4f}]"
        )

    print("\nCalibrated Inference: COMPLETED")


if __name__ == "__main__":
    main()
