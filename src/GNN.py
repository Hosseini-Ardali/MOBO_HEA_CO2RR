import torch
import torch.nn.functional as F
from torch.nn import GRU, Linear, ReLU, Sequential
from torch_geometric.nn import NNConv, Set2Set


# ============================================================
# Graph Neural Network (GNN) for adsorption energy prediction
# The model is based on a Message Passing Neural Network (MPNN)
# implemented with PyTorch Geometric using:
#   - Edge-conditioned NNConv message passing
#   - GRU iterative node updates
#   - Set2Set graph pooling
# References:
#   Gilmer et al., Neural Message Passing for Quantum Chemistry, 2017
#   Vinyals et al., Order Matters: Sequence to Sequence for Sets, 2015
# ============================================================


class NNConv_Model(torch.nn.Module):
    def __init__(self,dim_node_attr,dim_edge_attr,
                 node_embedding_dim,
                 edge_embedding_dim,device='cpu', aggr='mean', processing_steps=3, num_layers=1, num_iter=3):
        super().__init__()
        self.num_iter=num_iter
        self.lin0 = torch.nn.Linear(dim_node_attr, node_embedding_dim)

        nn = Sequential(Linear(dim_edge_attr, edge_embedding_dim),
                        ReLU(),
                        Linear(edge_embedding_dim, node_embedding_dim * node_embedding_dim))
        self.conv = NNConv(node_embedding_dim, node_embedding_dim, nn, aggr=aggr)
        self.gru = GRU(node_embedding_dim, node_embedding_dim)

        self.set2set = Set2Set(node_embedding_dim, processing_steps=processing_steps, num_layers=num_layers)
        self.lin1 = torch.nn.Linear(2 * node_embedding_dim, node_embedding_dim)
        self.lin2 = torch.nn.Linear(node_embedding_dim, 1)
        self.device = device
    def forward(self, data):
        data = data.to(self.device)  

        out = F.relu(self.lin0(data.x))
        h = out.unsqueeze(0)

        for i in range(self.num_iter):
            m = F.relu(self.conv(out, data.edge_index, data.edge_attr))
            out, h = self.gru(m.unsqueeze(0), h)
            out = out.squeeze(0)

        out = self.set2set(out, data.batch)
        out = F.relu(self.lin1(out))
        out = self.lin2(out)
        return out.view(-1)
    
def predict(model, loader, batch_size,device):
    model.eval()
    pred = []
    for data in loader:
        data = data.to(device)
        pred += model(data).reshape([batch_size]).tolist()
    return pred

    
def GNN_model(device="cpu" , dtype = torch.float32):

    config = {'aggr': 'mean',
            'node_embedding_dim': 64,
            'edge_embedding_dim': 128,
            'processing_steps': 2,
            'num_layers': 1,
            'num_iter': 3}
    device = device
    torch.set_default_dtype(dtype)

    gnn_model = NNConv_Model(
        dim_node_attr=30,
        dim_edge_attr=31,
        node_embedding_dim=config["node_embedding_dim"],
        edge_embedding_dim=config["edge_embedding_dim"],
        device=device,
        aggr=config["aggr"],
        processing_steps=config["processing_steps"],
        num_layers=config["num_layers"],
        num_iter=config["num_iter"], 
    )
    gnn_model.load_state_dict(torch.load('GNN_Model.pth', map_location=torch.device('cpu')))
    gnn_model.eval()
    gnn_model.to(device)
    return gnn_model


