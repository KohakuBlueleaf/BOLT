# A relation line that lands on an in-entry

In (ELIM) of `formulation.md` 9.1, the first field response to a line that
enters a cell with no ray part, including a `FIELD_ONLY` cell, is the cell's
field operator on the bin it enters. As for a lamp line (`implementation.md`
6.5), the line ends on that **IN**, before the response. A table supplied by
the framework for a field-only cell does not make that cell a source of
relation lines: walking its own in-entries would return each to itself.

An exit's extra landing share is allowed only when its field transport
column uses the corresponding split. At later relation stages and in the
particle tally, `can_continue` on the sending OUT gates that extra share;
when disabled, keep the ordinary ray share. This gate does not discard a
line that has already reached a field-only receiver.

## Equation (implementation 6.4, 6.6–6.7)

Let `D` be the relation rows targeting IN, `G` the other relation rows, and
`B` the cells' field blocks with the chosen KEPT blocks omitted and the
private exit shares applied. Both relation parts take IN and private sources.
Store `D` in the same sparse relation, using the actual global IN numbers.
Let `u` hold OUT and private flux, `H` be ordinary field transport, `a` the
lamp's `laid_in` and `z` the IN flux from relation lines. Then

    x_IN = H u + z + a,     x_private = u_private
    u = S + (B + G) x,      z = D x.

The loop holds `z` in the otherwise unused IN positions of its iterate.
`u + H u` on those positions therefore includes the last round's `z`;
applying the combined operator to `a` once on the right includes `D a`.
The next round applies the receiver's blocks to that flux exactly once.
The stop includes changes of `z`. The coarse space still prolongs to OUT and
private only; restricting the next residual uses `H d + d_IN` at IN for a
change `d` of the iterate. The public solution keeps `u` zero on IN and
`xu = H u`; `in_field` includes **both** kinds of IN deposit, for callbacks,
differences and the cell ledger.

## Ledger and a distinguishing check

Per source, the walk records `laid_in` separately from `landed` (OUT and
private). The relation's `lost` excludes **all** three targets. The solve
counts `z` as rays returning to field and as receiver input, not as external
power or a loss. Only `a` enters the field ledger's `laid_in`. The separate
`relation_in` total is the sum of the solved IN transfers, not a source.

A unit flux sent wholly by lines to one IN of a field-only cell whose table
passes half to a single OUT facing the sink gives one on that IN, zero on
other INs, half at the sink and half taken by the cell. The line loss is
zero. Check the IN address and the OUT response as well as the residual:
booking the whole unit as lost could close the ledger without either one.
