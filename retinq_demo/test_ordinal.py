"""CPU checks for experiment H. No data or pretrained weights required."""
import math
import torch
from .ordinal_loss import ordinal_loss, ordinal_targets
from .ordinal_model import OrdinalHead, OrdinalRetinQ, predict_grade


def test_loss_and_gradient():
    y = torch.arange(5)
    z = torch.zeros(5, 4, requires_grad=True)
    loss = ordinal_loss(z, y)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(4 * math.log(2)))
    torch.testing.assert_close(z.grad, (0.5 - ordinal_targets(y)) / 5)


def test_all_grades():
    head = OrdinalHead(1)
    with torch.no_grad():
        head.score.weight.fill_(1)
        z = head(torch.arange(-2., 3.).unsqueeze(1))
    torch.testing.assert_close(predict_grade(z), torch.arange(5))


def test_order_after_update():
    head = OrdinalHead(1)
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    x = torch.arange(-2., 3.).unsqueeze(1)
    loss = ordinal_loss(head(x), torch.arange(5))
    loss.backward()
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    opt.step()
    probs = head(x).sigmoid()
    assert (probs[:, :-1] >= probs[:, 1:]).all()


def test_resnet_forward():
    model = OrdinalRetinQ(pretrained=False).eval()
    with torch.inference_mode():
        z = model(torch.zeros(2, 3, 256, 256))
    assert z.shape == (2, 4)
    assert torch.isfinite(z).all()
    assert (z[:, :-1] >= z[:, 1:]).all()
