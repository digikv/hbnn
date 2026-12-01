/* hbnn tests (hbcheck): hbmk2 -orun test_hbnn.prg ../hbnn.hbc ../../hbcheck/hbcheck.hbm && run */

STATIC FUNCTION RandRows( nRows, nCols )
   LOCAL a := Array( nRows ), i, j
   FOR i := 1 TO nRows
      a[ i ] := Array( nCols )
      FOR j := 1 TO nCols
         a[ i ][ j ] := hb_Random( -1, 1 )
      NEXT
   NEXT
RETURN a

STATIC FUNCTION Probs( nRows, nCols )      /* rows that sum to 1 */
   LOCAL a := RandRows( nRows, nCols ), r, s, j
   FOR EACH r IN a
      s := 0
      FOR j := 1 TO nCols
         r[ j ] := Abs( r[ j ] ) + 0.05
         s += r[ j ]
      NEXT
      FOR j := 1 TO nCols
         r[ j ] /= s
      NEXT
   NEXT
RETURN a

STATIC FUNCTION Bits( nRows, nCols )
   LOCAL a := RandRows( nRows, nCols ), r, j
   FOR EACH r IN a
      FOR j := 1 TO nCols
         r[ j ] := IIF( r[ j ] > 0, 1, 0 )
      NEXT
   NEXT
RETURN a

PROCEDURE Setup()
   NN_SEED( 42 )
RETURN

PROCEDURE Test_GradCheck_Dense_Mse()
   LOCAL h := NN_MODEL( 5 )
   NN_DENSE( h, 7 ); NN_TANH( h ); NN_DENSE( h, 3 )
   NN_COMPILE( h, "mse", "sgd", 0.1 )
   ASSERT NN_GRADCHECK( h, RandRows( 6, 5 ), RandRows( 6, 3 ) ) < 0.05
RETURN

PROCEDURE Test_GradCheck_CrossEntropy()
   LOCAL h := NN_MODEL( 4 )
   NN_DENSE( h, 8 ); NN_SIGMOID( h ); NN_DENSE( h, 5 )
   NN_COMPILE( h, "crossentropy" )
   ASSERT NN_GRADCHECK( h, RandRows( 6, 4 ), Probs( 6, 5 ) ) < 0.05
RETURN

PROCEDURE Test_GradCheck_Binary()
   LOCAL h := NN_MODEL( 4 )
   NN_DENSE( h, 6 ); NN_TANH( h ); NN_DENSE( h, 2 )
   NN_COMPILE( h, "binary" )
   ASSERT NN_GRADCHECK( h, RandRows( 6, 4 ), Bits( 6, 2 ) ) < 0.05
RETURN

PROCEDURE Test_GradCheck_Conv()
   LOCAL h := NN_MODEL( { 2, 6, 6 } )
   NN_CONV2D( h, 3, 3 ); NN_TANH( h )                 /* same: 3 x 6 x 6 */
   NN_CONV2D( h, 4, 3, 0, 1 ); NN_SIGMOID( h )        /* valid: 4 x 4 x 4 */
   NN_MAXPOOL( h, 2 )                                 /* 4 x 2 x 2 */
   NN_FLATTEN( h ); NN_DENSE( h, 3 )
   NN_COMPILE( h, "crossentropy" )
   ASSERT NN_GRADCHECK( h, RandRows( 3, 72 ), Probs( 3, 3 ) ) < 0.05
RETURN

PROCEDURE Test_GradCheck_Stride()
   LOCAL h := NN_MODEL( { 1, 7, 7 } )
   NN_CONV2D( h, 2, 3, 1, 2 ); NN_TANH( h )           /* 2 x 4 x 4 */
   NN_FLATTEN( h ); NN_DENSE( h, 2 )
   NN_COMPILE( h, "mse" )
   ASSERT NN_GRADCHECK( h, RandRows( 4, 49 ), RandRows( 4, 2 ) ) < 0.05
RETURN

PROCEDURE Test_Shapes()
   LOCAL h := NN_MODEL( { 1, 28, 28 } )
   NN_CONV2D( h, 8, 3 ); NN_RELU( h ); NN_MAXPOOL( h, 2 )
   NN_CONV2D( h, 16, 3 ); NN_RELU( h ); NN_MAXPOOL( h, 2 )
   NN_FLATTEN( h ); NN_DENSE( h, 10 )
   ASSERT NN_PARAMS( h ) IS 8 * 9 + 8 + 16 * 8 * 9 + 16 + 16 * 7 * 7 * 10 + 10
   ASSERT "Conv2D" $ NN_SUMMARY( h )
   ASSERT "16 x   7 x   7" $ NN_SUMMARY( h )
   ASSERT ERROR NN_CONV2D( NN_MODEL( { 1, 2, 2 } ), 4, 5, 0 ) CONTAINS "does not fit"
   ASSERT ERROR NN_PREDICT( h, { 1, 2, 3 } ) CONTAINS "the model takes 784"
RETURN

PROCEDURE Test_Xor()
   LOCAL h := NN_MODEL( 2 ), x := { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } }, y := { { 0 }, { 1 }, { 1 }, { 0 } }, a
   NN_DENSE( h, 8 ); NN_TANH( h ); NN_DENSE( h, 1 )
   NN_COMPILE( h, "binary", "adam", 0.05 )
   a := NN_FIT( h, x, y, 300, 4 )
   ASSERT Len( a ) IS 300
   ASSERT ATail( a ) < a[ 1 ] / 10 MESSAGE "the loss falls"
   ASSERT NN_EVALUATE( h, x, y )[ 2 ] IS 1.0 MESSAGE "all four right"
   a := NN_PREDICT( h, { 1, 0 } )
   ASSERT a[ 1 ] > 0.8
RETURN

/* y = 3 a - 2 b + 1: a linear layer finds the weights (SGD) */
PROCEDURE Test_Regression_Sgd()
   LOCAL h := NN_MODEL( 2 ), x := RandRows( 200, 2 ), y := {}, r
   FOR EACH r IN x
      AAdd( y, { 3 * r[ 1 ] - 2 * r[ 2 ] + 1 } )
   NEXT
   NN_DENSE( h, 1 )
   NN_COMPILE( h, "mse", "sgd", 0.1, 0.9 )
   NN_FIT( h, x, y, 60, 20 )
   ASSERT NN_PREDICT( h, { 0.5, 0.5 } )[ 1 ] NEAR 1.5 TOL 0.01
   ASSERT NN_EVALUATE( h, x, y )[ 1 ] < 0.0001
RETURN

/* the fit stops when the block returns .F. */
PROCEDURE Test_Fit_Stop()
   LOCAL h := NN_MODEL( 2 ), n := 0
   NN_DENSE( h, 1 ); NN_COMPILE( h, "mse" )
   ASSERT Len( NN_FIT( h, { { 1, 2 } }, { { 3 } }, 50, 1, {| e | n := e, e < 5 } ) ) IS 5
   ASSERT n IS 5
RETURN

PROCEDURE Test_SaveLoad()
   LOCAL h := NN_MODEL( { 1, 6, 6 } ), h2, x := RandRows( 5, 36 ), cFile := HC_TempDir() + "m.nn"
   NN_CONV2D( h, 3, 3 ); NN_RELU( h ); NN_MAXPOOL( h, 2 ); NN_DROPOUT( h, 0.25 )
   NN_FLATTEN( h ); NN_DENSE( h, 4 )
   NN_COMPILE( h, "crossentropy", "adam", 0.002 )
   ASSERT NN_SAVE( h, cFile )
   h2 := NN_LOAD( cFile )
   ASSERT h2 != NIL
   ASSERT NN_SUMMARY( h2 ) IS NN_SUMMARY( h )
   ASSERT NN_PREDICT( h2, x ) IS NN_PREDICT( h, x )
   ASSERT NN_LOAD( HC_TempDir() + "none.nn" ) IS NIL
   hb_MemoWrit( cFile, "junk" )
   ASSERT NN_LOAD( cFile ) IS NIL
RETURN

PROCEDURE Test_Softmax_Rows()
   LOCAL h := NN_MODEL( 3 ), a, r, s
   NN_DENSE( h, 4 ); NN_COMPILE( h, "crossentropy" )
   a := NN_PREDICT( h, RandRows( 10, 3 ) )
   FOR EACH r IN a
      s := 0
      AEval( r, {| v | s += v } )
      ASSERT s NEAR 1 TOL 0.00001
   NEXT
RETURN

PROCEDURE Test_Data()
   LOCAL d := NN_DATA( { { 1, 2, 3 }, { 4, 5, 6 } } ), b, o
   ASSERT NN_DATAROWS( d ) IS 2
   ASSERT NN_DATACOLS( d ) IS 3
   ASSERT NN_DATAROW( d, 2 ) IS { 4.0, 5.0, 6.0 }
   ASSERT NN_DATAROW( d, 3 ) IS NIL
   ASSERT NN_DATAROW( NN_DATASLICE( d, 2, 1 ), 1 ) IS { 4.0, 5.0, 6.0 }
   ASSERT Len( NN_DATAFLOATS( d ) ) IS 24
   ASSERT NN_DATAROW( NN_DATA( NN_DATAFLOATS( d ), 3 ), 1 ) IS { 1.0, 2.0, 3.0 }
   b := NN_DATABYTES( Chr( 0 ) + Chr( 255 ) + Chr( 51 ) + Chr( 102 ), 2, 1 / 255 )
   ASSERT NN_DATAROW( b, 2 )[ 2 ] NEAR 0.4 TOL 0.000001
   o := NN_DATAONEHOT( { 2, 0 }, 3 )
   ASSERT NN_DATAROW( o, 1 ) IS { 0.0, 0.0, 1.0 }
   ASSERT NN_DATAROW( NN_DATAONEHOT( Chr( 1 ), 3 ), 1 ) IS { 0.0, 1.0, 0.0 }
   ASSERT ERROR NN_DATA( { { 1, 2 }, { 3 } } ) CONTAINS "rows"
RETURN

PROCEDURE Test_Predictor()
   LOCAL h := NN_MODEL( { 2, 3, 3 } ), a
   NN_CONV2D( h, 4, 3 ); NN_FLATTEN( h ); NN_DENSE( h, 5 )
   NN_COMPILE( h, "crossentropy" )
   a := NN_PREDICTOR( h )
   ASSERT Len( a ) IS 5
   ASSERT ValType( a[ 1 ] ) IS "P"
   ASSERT ValType( a[ 2 ] ) IS "P"
   ASSERT a[ 4 ] IS 18
   ASSERT a[ 5 ] IS 5
   ASSERT ERROR NN_PREDICTOR( NN_MODEL( 3 ) ) CONTAINS "layers"
RETURN
