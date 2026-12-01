/* mnist.prg: handwritten digits (MNIST, yann.lecun.com/exdb/mnist), the
 * classic test of neural networks. The 4 files (unpacked) in tests/data.
 *   hbmk2 mnist.prg ../hbnn.hbc && mnist [mlp|cnn] [nEpochs] [nTrainRows]
 */

PROCEDURE Main( cKind, cEpochs, cRows )

   LOCAL xTrain, yTrain, xTest, yTest, h, t, a, nEpochs := Val( hb_defaultValue( cEpochs, "3" ) )
   LOCAL nRows := Val( hb_defaultValue( cRows, "60000" ) )

   cKind := Lower( hb_defaultValue( cKind, "mlp" ) )
   NN_SEED( 1 )
   xTrain := NN_DATABYTES( SubStr( hb_MemoRead( "data/train-images-idx3-ubyte" ), 17, nRows * 784 ), 784, 1 / 255 )
   yTrain := NN_DATAONEHOT( SubStr( hb_MemoRead( "data/train-labels-idx1-ubyte" ), 9, nRows ), 10 )
   xTest := NN_DATABYTES( SubStr( hb_MemoRead( "data/t10k-images-idx3-ubyte" ), 17 ), 784, 1 / 255 )
   yTest := NN_DATAONEHOT( SubStr( hb_MemoRead( "data/t10k-labels-idx1-ubyte" ), 9 ), 10 )
   ? "train", hb_ntos( NN_DATAROWS( xTrain ) ), "test", hb_ntos( NN_DATAROWS( xTest ) )

   IF cKind == "cnn"
      h := NN_MODEL( { 1, 28, 28 } )
      NN_CONV2D( h, 8, 3 ); NN_RELU( h ); NN_MAXPOOL( h, 2 )        /* 8 x 14 x 14 */
      NN_CONV2D( h, 16, 3 ); NN_RELU( h ); NN_MAXPOOL( h, 2 )       /* 16 x 7 x 7 */
      NN_FLATTEN( h ); NN_DENSE( h, 10 )
   ELSE
      h := NN_MODEL( 784 )
      NN_DENSE( h, 128 ); NN_RELU( h ); NN_DENSE( h, 10 )
   ENDIF
   NN_COMPILE( h, "crossentropy", "adam", 0.001 )
   ? NN_SUMMARY( h )
   t := hb_MilliSeconds()
   NN_FIT( h, xTrain, yTrain, nEpochs, 32, {| e, l | ;
      QOut( "epoch", hb_ntos( e ), "loss", hb_ntos( Round( l, 4 ) ), ;
            "test accuracy", hb_ntos( Round( NN_EVALUATE( h, xTest, yTest )[ 2 ] * 100, 2 ) ) + "%", ;
            hb_ntos( Round( ( hb_MilliSeconds() - t ) / 1000, 1 ) ) + " s" ), .T. } )
   a := NN_EVALUATE( h, xTest, yTest )
   ? "test accuracy", hb_ntos( Round( a[ 2 ] * 100, 2 ) ) + "%"
   NN_SAVE( h, "mnist_" + cKind + ".nn" )

RETURN
