# docs

The formulation of BOLT as reference text, and the specification of its C++ implementation.

| file | what it holds |
| --- | --- |
| [`formulation.md`](formulation.md) | the mathematics the articles rest on: the interface light field, the exact reformulation \(y=MHy+s\) and its regrouping of the Neumann series, the contract (C1)-(C4) and what a cell answers, the read-out, finite representation and the cut by the first smoothing event, path tracing as a specialization, numerical consistency, and (section 9) "Two carriers in general, the one error of the field, the read by carriers". Every equation has a bold name; the articles refer to equations by these names. |
| [`contract.md`](contract.md) | the cell contract in full: the candidate definitions K0 to K5 of what a cell must answer, the three facts each is judged by, their comparison and counts, and the checks of the cell-contract study (`../studies/cell_contract/`) with their numbers. |
| [`implementation.md`](implementation.md) | the specification of `../cpp/`, the implementation on the CPU: what each stage computes and by which identity it is checked, from the rules that hold everywhere through the scene, ownership, the interface, the empty space, the unified cell, the solve and the read, the truth for the stages, the checks, the scenes, sharp events and the ray end's materials. It is written from the formulation; where the two disagree the formulation is right. |
