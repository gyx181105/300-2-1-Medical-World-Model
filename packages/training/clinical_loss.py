"""Single-visit clinical supervision through the frozen observation decoder."""
import torch


def clinical_prediction_loss(model, batch, states):
    output = model.predict_windows(batch, states, 1)
    valid = output["valid"]
    observed = ~batch["missing"][:, 1:][valid].bool()
    predicted = model.observation.reconstructor(output["prediction"][valid])
    target = batch["features"][:, 1:][valid]
    # Select observed entries before subtraction; missing targets may be NaN.
    if not observed.any():
        return predicted.sum() * 0.0
    return (predicted[observed] - target[observed]).square().mean()
