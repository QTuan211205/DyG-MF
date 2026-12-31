# Questions for the DyG-MF authors

Draft only, not sent. Paper: arXiv:2502.06117.

Hello, and thank you for releasing the code. We are re-implementing DyG-MF in Python for a course project and would appreciate help with five details we could not determine from the paper or the repository.

1. **Edges between SYN snapshots.** When three vertices per community move in SYN-FIX, are the edges among the other vertices kept from the previous snapshot, or is every edge sampled again? In our implementation, Eq. 14 works much better when they are kept.

2. **Percentage of dynamic nodes for SYN-FIX and SYN-VAR.** Was it 16% as in Section 5.5? Because Eq. 14 averages over t-1, t and t+1, it scores nodes that move at t+1 as highly as nodes that move at t. On our graphs this means up to 24/128 = 18.75% of nodes for SYN-FIX and 64/256 = 25% for SYN-VAR have to be updated before every moved node is included.

3. **`realde`, line 7 scoring, and `.p` initialization in `dyesP.m` / `esP.m`.**
   - Nodes with `realde ~= 0` that rank below 30 are added to the updated set (`dyesP.m`, lines 14–22). What does `realde` contain, and was it used for the results in Table 2?
   - The change score on line 7 is `CA = (0.64*A2 + 0.36*(A1+A3))./3`, whose weights sum to `1.36/3` instead of `1`, so even unchanged nodes receive a non-zero score proportional to `sqrt(degree)`. It also omits the relative-position shift term. Is there a newer version that implements Eq. 14?
   - Ground-truth labels `real1` / `real2` are passed into the encoded files `Initialize.p`, `Initialize2.p` (`esP.m`, lines 450 and 489) and `Initialize3.p` (`dyesP.m`, line 78). In our black-box audit on MATLAB R2026b (`results/matlab_audit/init_leak_test.csv`), `Initialize.p` outputs a binary `[0, 1]` matrix `H1` (`28x32`) whose non-landmark columns match the ground-truth same-cluster indicator `real1(landmark) == real1(label1)'` (`DiffPermH = 0`, `DiffRandH = 1.0`, `ExactMatchSameClusterH = 0.8125`), and `B1` (`28x32`) likewise changes with `real1` (`DiffPermB = 0`, `DiffRandB = 1.0`), while `Initialize2.p` (`Unrecognized function or variable 'v1'`) and `Initialize3.p` (`Unrecognized function or variable 'kk'`) throw runtime errors. Were those `.p` files used for Table 2, or is there an updated unsupervised initialization version?

4. **Graph statistics.** Table 1 lists 1,248,231 edges for SYN-FIX, but ten snapshots of 128 nodes have at most 81,280 undirected edges. Could you share the average degree or the generated graphs?

5. **Dublin snapshots.** The SocioPatterns Infectious file (`ia-contacts_dublin`, 10,972 nodes and 415,912 interactions) matches Table 1, but every node appears on only one of the 69 days, and the largest connected component has 410 nodes. How were the 5 snapshots constructed for evaluating SEU (`mu = 16%`) and the noisy-edge experiment (Fig. 6)?

Thank you for your time.
