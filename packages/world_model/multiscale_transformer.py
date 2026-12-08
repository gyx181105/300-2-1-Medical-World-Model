"""Experimental soft time-scale priors, not hard clinical state partitions."""
from .dual_axis_transformer import DualAxisTransformerEncoder

class MultiScaleTransformerEncoder(DualAxisTransformerEncoder):
    def __init__(self, *args, num_heads=4, scales=None, **kwargs):
        defaults = [1., 7., 30., 180.]
        super().__init__(*args, num_heads=num_heads,
                         scales=scales if scales is not None else [defaults[i % 4] for i in range(num_heads)], **kwargs)
