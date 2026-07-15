# Experimental Evaluation Report
## SAC-AlphaLR on Apple Store Inventory Environments

### Environments Tested

- **Single-Echelon (Baseline)**
- **Multi-Echelon (2-Tier)**
- **Perishable Inventory**
- **Stochastic Supply**

### Results Summary

**Single-Echelon (Original)**:
- Avg Cost (last 20 ep): 66,213,886,051 VND
- Best Cost: 41,276,441,008 VND
- Stockout Ratio: 0.5238
- Training Time: 2950.7s

**Multi-Echelon (2-Tier)**:
- Avg Cost (last 20 ep): 118,687,889,198 VND
- Best Cost: 69,061,837,856 VND
- Stockout Ratio: 0.0022
- Training Time: 2165.6s

**Perishable Inventory**:
- Avg Cost (last 20 ep): 84,465,786,313 VND
- Best Cost: 42,448,903,064 VND
- Stockout Ratio: 0.6184
- Training Time: 1930.3s

**Stochastic Supply**:
- Avg Cost (last 20 ep): 91,828,834,800 VND
- Best Cost: 42,195,639,000 VND
- Stockout Ratio: 0.6085
- Training Time: 1900.9s

### Key Findings

1. The **Multi-Echelon environment** captures the warehouse-retail dynamics from the Apple Store context, requiring coordinated decisions at both levels.
2. The **Perishable environment** adds expiration risk, forcing the agent to balance fresh stock ordering against potential waste.
3. The **Stochastic Supply environment** introduces lead time and supply uncertainty, testing the agent's ability to plan ahead under uncertainty.

### Comparison to Literature (Zhang et al., 2025)

- The original paper tests only a single-echelon FMCG system with stable demand.
- Our work extends to the Apple Store domain with realistic demand patterns (holidays, seasonality).
- We introduce three new challenging environments that better reflect real-world supply chain complexity.