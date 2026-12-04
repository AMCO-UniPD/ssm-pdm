# PHM18 predictive maintenance

Language for evaluating remaining useful life on the PHM18 benchmark.

## Language

**Life**:
A run-to-failure segment for a tool, ending at a labeled failure. A life can contain many prediction windows; those are not separate lives.
_Avoid_: Lifes, fold

**Fault mode**:
The category of failure that ends a **Life**. In PHM18, F1 is low pressure, F2 is high pressure, and F3 is leak.
_Avoid_: Fold

**Temporal holdout**:
The later PHM18 test partition, separate from the earlier training archive. A tool can occur in both partitions; being held out does not mean the tool is unseen.
_Avoid_: Unseen-tool holdout

**Training fold**:
One cross-validation partition of the earlier training archive. Each benchmark S4D training fold has five quantile checkpoints; all folds are evaluated on the same **Temporal holdout**.
_Avoid_: Fault mode, independent test replicate
