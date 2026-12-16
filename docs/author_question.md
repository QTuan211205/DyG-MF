# Questions for the DyG-MF authors

Draft only, not sent. Paper: arXiv:2502.06117.

Hello, and thank you for releasing the code. We are re-implementing DyG-MF in Python for a course project and would appreciate help with four details we could not determine from the paper or the repository.

1. **Edges between SYN snapshots.** When three vertices per community move in SYN-FIX, are the edges among the other vertices kept from the previous snapshot, or is every edge sampled again? In our implementation, Eq. 14 works much better when they are kept.

2. **Percentage of dynamic nodes for SYN-FIX and SYN-VAR.** Was it 16% as in Section 5.5? Because Eq. 14 averages over t-1, t and t+1, it scores nodes that move at t+1 as highly as nodes that move at t. On our graphs this means up to 24/128 = 18.75% of nodes for SYN-FIX and 64/256 = 25% for SYN-VAR have to be updated before every moved node is included.

3. **`realde` in `dyesP.m`.** Nodes with `realde ~= 0` that rank below 30 are added to the updated set (lines 12-19). What does `realde` contain, and was it used for the results in Table 2? The change score in that file also has no "relative positions shift" term; is there a newer version that implements Eq. 14?

4. **Graph statistics.** Table 1 lists 1,248,231 edges for SYN-FIX, but ten snapshots of 128 nodes have at most 81,280 undirected edges. Could you share the average degree or the generated graphs?

Thank you for your time.
