import torch
import torch.nn.functional as F

# a tiny table: 4 rows, 3 numbers each
torch.manual_seed(1)
E = torch.randn(4, 3)
print("table E:")
for i, row in enumerate(E):
    print(i, [round(x, 3) for x in row.tolist()])

# look up row 2 in two ways
i = torch.tensor([2])
xenc = F.one_hot(i, num_classes=4).float()
print("one-hot for 2:", [round(x, 1) for x in xenc[0].tolist()])
print("one-hot @ E:  ", [round(x, 3) for x in (xenc @ E)[0].tolist()])
print("just E[2]:    ", [round(x, 3) for x in E[2].tolist()])
