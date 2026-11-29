"""Mathematical checks for the external-model adaptations and table aggregation."""
import torch

from models.recent_baselines import LGFMLTG, MeanSAGE
from scripts.recent_comparison_queue import endpoints


def test_graphsage_uses_neighbor_mean_and_separate_self():
    layer = MeanSAGE(1, 2)
    with torch.no_grad():
        layer.linear.weight.copy_(torch.eye(2))
        layer.linear.bias.zero_()
    x = torch.tensor([[[2.], [4.], [12.]]])
    adjacency = torch.tensor([[[1., -0.7, 0.8], [-0.7, 1., 0.], [0.8, 0., 1.]]])
    torch.testing.assert_close(layer(x, adjacency), torch.tensor([[[2., 8.], [4., 2.], [12., 2.]]]))


def test_correlation_sign_threshold_and_constant_variable():
    # correlation_graph is independent of the neural network parameters.
    obj = object.__new__(LGFMLTG)
    obj.threshold = 0.5
    x = torch.tensor([[[1., 2., 3., 4.], [4., 3., 2., 1.], [3., 3., 3., 3.]]])
    graph = obj.correlation_graph(x)
    torch.testing.assert_close(graph, torch.tensor([[[1., -1., 0.], [-1., 1., 0.], [0., 0., 0.]]]))


def test_robustness_averages_five_subtypes_not_four_display_columns():
    data = {'clean': {'accuracy': 0.9}}
    for subtype, value in [('gaussian_noise', 0.1), ('random_missing', 0.2),
                           ('continuous_missing', 0.4), ('drift', 0.8), ('time_shift', 1.0)]:
        for strength in range(4):
            data[f'{subtype}={strength}'] = {'accuracy': value}
    result = endpoints(data, 'protocol_1', 'accuracy')
    assert abs(result['Missing'] - 0.3) < 1e-10
    assert abs(result['Avg. Robustness'] - 0.5) < 1e-10
    assert result['Clean'] == 0.9
