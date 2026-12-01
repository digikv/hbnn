# hbnn

Neural networks for [Harbour](https://harbour.github.io/), like a small Keras: you build a model
from layers and train it with backpropagation. Everything runs in C (float32), with no
dependencies.

```harbour
LOCAL h := NN_MODEL( { 1, 28, 28 } )            // images 1 x 28 x 28

NN_CONV2D( h, 8, 3 ); NN_RELU( h ); NN_MAXPOOL( h, 2 )
NN_CONV2D( h, 16, 3 ); NN_RELU( h ); NN_MAXPOOL( h, 2 )
NN_FLATTEN( h ); NN_DENSE( h, 10 )
NN_COMPILE( h, "crossentropy", "adam", 0.001 )

NN_FIT( h, xTrain, yTrain, 3, 32 )              // 3 epochs, batches of 32
? NN_EVALUATE( h, xTest, yTest )[ 2 ]           // accuracy
NN_SAVE( h, "digits.nn" )
```

## MNIST

`tests/mnist.prg` learns the handwritten digits of MNIST: 60 000 images for training and
10 000 for the test (the files from yann.lecun.com/exdb/mnist go in `tests/data`).

| model | params | epochs | test accuracy | time |
|---|---|---|---|---|
| MLP 784-128-10 | 101 770 | 5 | 97.5 % | 85 s |
| CNN (2 x Conv2D + MaxPool, Dense) | 9 098 | 3 | 98.1 % | 163 s |

(One core, MinGW 32-bit.)

## Layers

| | |
|---|---|
| `NN_MODEL( nInputs \| { nC, nH, nW } )` | a model for rows of `nInputs` numbers, or images C x H x W (in a row: channel by channel, row by row) |
| `NN_DENSE( h, nOut )` | fully connected |
| `NN_CONV2D( h, nFilters, nKernel [, nPad, nStride ] )` | 2D convolution; pad default `nKernel / 2` (the same size), stride 1 |
| `NN_MAXPOOL( h, nSize )` | the largest of each `nSize x nSize` block |
| `NN_RELU( h )`, `NN_TANH( h )`, `NN_SIGMOID( h )` | activations |
| `NN_FLATTEN( h )` | an image as a row |
| `NN_DROPOUT( h, nRate )` | while training, zeroes outputs at random (against overfitting) |

Every layer function returns `h`. Weights start as He initialization.

## Training

| | |
|---|---|
| `NN_COMPILE( h, cLoss, cOptimizer, nRate [, nMomentum, nWeightDecay ] )` | `"mse"`, `"crossentropy"` (softmax; targets may be any probabilities, not only one-hot), `"binary"` (sigmoid, for each output); `"sgd"` (momentum, default 0.9) or `"adam"` |
| `NN_FIT( h, x, y, nEpochs, nBatch [, bEpoch ] )` | trains, returns the loss of each epoch; `bEpoch( nEpoch, nLoss )` after each epoch, `.F.` stops |
| `NN_TRAINBATCH( h, x, y )` | one step on a batch (your own loop) |
| `NN_PREDICT( h, x )` | the outputs (probabilities for crossentropy / binary); a row gives a row |
| `NN_EVALUATE( h, x, y )` | `{ nLoss, nAccuracy }` |
| `NN_SETRATE( h, nRate )` | changes the learning rate |
| `NN_SAVE( h, cFile )`, `NN_LOAD( cFile )` | the model and its weights |
| `NN_SUMMARY( h )`, `NN_PARAMS( h )`, `NN_SEED( n )` | |
| `NN_PREDICTOR( h )` | `{ pFunc, pModel, h, nIn, nOut }`: the model for C code of another library, which then needs no link to hbnn (see below) |

## Data

`x` and `y` are arrays of rows (`{ { 0, 1 }, { 1, 1 } }`) or NN_DATA tables. The tables keep
float32 numbers in C, which is faster and lighter for large sets.

| | |
|---|---|
| `NN_DATA( aRows )`, `NN_DATA( cFloat32, nCols )` | a table |
| `NN_DATABYTES( cBytes, nCols [, nScale ] )` | bytes as numbers: images (`1 / 255`) |
| `NN_DATAONEHOT( aClasses \| cBytes, nClasses )` | classes 0 .. n-1 as one-hot rows |
| `NN_DATAROWS()`, `NN_DATACOLS()`, `NN_DATAROW( d, n )`, `NN_DATASLICE( d, nFrom, nCount )`, `NN_DATAFLOATS( d )` | |

## Models in other libraries

`NN_PREDICTOR()` gives a C function and the model as pointers:

```c
int func( void * pModel, const float * x, int nRows, float * out );
```

`x` holds `nRows * nIn` numbers. `out` gets `nRows * nOut` outputs, after the activation of
the loss (for example, probabilities). The function returns `nOut`. The library that calls it
keeps the array and with it the model (`h`). [hbgo](https://github.com/digikv/hbgo) uses this
for its policy network: `GO_SETPOLICY( NN_PREDICTOR( hModel ) )`.

## Build and use

```
git clone https://github.com/digikv/hbnn
cd hbnn && hbmk2 hbnn.hbp && cd ..

hbmk2 myprog.prg hbnn/hbnn.hbc
```

Tested with Harbour 3.2 on Windows (MinGW) and Linux (gcc 64-bit).

## Tests

```
cd tests
hbmk2 -orun test_hbnn.prg ../hbnn.hbc ../../hbcheck/hbcheck.hbm && run
```

The tests use [hbcheck](https://github.com/digikv/hbcheck).

- `NN_GRADCHECK()` compares the gradients of backpropagation with numeric ones for every kind
  of layer and loss. A wrong derivative gives an error near 1; correct code stays below 0.05.
- The tests also train XOR and a linear regression, and check save / load, softmax, and the
  data functions.

## Plans

- Residual blocks and batch normalization, for deeper networks.
- Using all the cores of the processor.
- Networks for the game of Go ([hbgo](https://github.com/digikv/hbgo)): a policy network
  that tells the search which moves to look at.

## License

The same license as Harbour: GPL 2 or later, with the Harbour exception, which allows linking
into programs under any license (see `LICENSE.txt`).

## Support

This library is developed in my spare time. If it helps you in your work, a voluntary donation to support further development is warmly appreciated:

- **PayPal:** `digikv@yahoo.com` ([donate](https://www.paypal.com/donate/?business=digikv%40yahoo.com&currency_code=EUR))
