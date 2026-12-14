                              Condition  Folds      Accuracy      Macro-F1
                  core (original clips)     10 0.724 ± 0.055 0.738 ± 0.059
                                + pitch     10 0.736 ± 0.056 0.744 ± 0.053
                              + stretch     10 0.726 ± 0.058 0.732 ± 0.058
                     + pitch or stretch     10 0.728 ± 0.071 0.747 ± 0.057
          core, BCE loss (loss control)     10 0.742 ± 0.054 0.756 ± 0.041
                         + 2-clip mixes     10 0.728 ± 0.045 0.734 ± 0.043
          + 2-clip mixes, pitch/stretch     10 0.727 ± 0.054 0.737 ± 0.050
                         + 3-clip mixes     10 0.731 ± 0.054 0.739 ± 0.045
                 + 2-clip mixes + noise     10 0.703 ± 0.056 0.718 ± 0.053
                             SVM (MFCC)     10 0.630 ± 0.037 0.642 ± 0.037
PANNs CNN14 + LR (pretrained reference)     10 0.821 ± 0.031 0.826 ± 0.034
   AST, AudioSet-pretrained, fine-tuned     10 0.849 ± 0.049 0.859 ± 0.044