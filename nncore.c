/*
 * nncore.c - hbnn, neural networks for Harbour: a sequential model of
 * layers (Dense, Conv2D, MaxPool, ReLU, Tanh, Sigmoid, Flatten, Dropout),
 * trained by backpropagation with SGD (momentum) or Adam, all in C, float32,
 * no dependencies.
 *
 * Data: a sample is a row of numbers; an image is C x H x W in a row
 * (channel by channel, row by row). Data sets are NN_DATA tables (float32 in
 * C) or Harbour arrays of rows.
 *
 *   NN_MODEL( nInputs | { nC, nH, nW } )        -> hModel
 *   NN_DENSE( h, nOut ), NN_CONV2D( h, nFilters, nKernel [, nPad, nStride ] )
 *   NN_MAXPOOL( h, nSize ), NN_RELU( h ), NN_TANH( h ), NN_SIGMOID( h ),
 *   NN_FLATTEN( h ), NN_DROPOUT( h, nRate )      -> h
 *   NN_COMPILE( h, cLoss, cOptimizer, nRate [, nMomentum, nWeightDecay ] )
 *        cLoss "mse" | "crossentropy" (softmax) | "binary" (sigmoid)
 *        cOptimizer "sgd" | "adam"
 *   NN_FIT( h, xData, yData, nEpochs, nBatch [, bEpoch ] ) -> aLosses
 *        bEpoch( nEpoch, nLoss ): .F. stops
 *   NN_TRAINBATCH( h, xData, yData )             -> nLoss (one step)
 *   NN_PREDICT( h, xData | aSample )             -> aRows | aRow
 *   NN_EVALUATE( h, xData, yData )               -> { nLoss, nAccuracy }
 *   NN_SAVE( h, cFile ) -> lOk, NN_LOAD( cFile ) -> hModel | NIL
 *   NN_SUMMARY( h ) -> cText, NN_PARAMS( h ) -> nParams, NN_SEED( n )
 *   NN_SETRATE( h, nRate ) -> nOldRate
 *   NN_PREDICTOR( h ) -> { pFunc, pModel, h, nIn, nOut } (for C callers)
 *
 *   NN_DATA( aRows | cFloat32, [ nCols ] )        -> hData
 *   NN_DATABYTES( cBytes, nCols [, nScale ] )      -> hData (bytes * nScale)
 *   NN_DATAONEHOT( aClasses | cBytes, nClasses )   -> hData (classes 0 .. n-1)
 *   NN_DATAROWS( hData ), NN_DATACOLS( hData ), NN_DATAROW( hData, n ) -> aRow
 *   NN_DATASLICE( hData, nFrom, nCount )           -> hData (rows nFrom ..)
 *   NN_DATAFLOATS( hData )                         -> cFloat32
 *
 *   NN_GRADCHECK( h, xData, yData [, lPerLayer ] ) -> nError (tests)
 *
 * Copyright 2026 Srdjan Dragojlovic. License: the Harbour license (GPL 2 or
 * later with the Harbour exception), see LICENSE.txt
 */

#include "hbapi.h"
#include "hbapiitm.h"
#include "hbapierr.h"
#include "hbapifs.h"
#include "hbvm.h"

#include <string.h>
#include <math.h>

/* ------------------------------------------------------------ random */

static HB_U64 s_rnd = 0x9E3779B97F4A7C15ULL;

static HB_U64 nn_rand64( void )
{
   s_rnd ^= s_rnd >> 12;
   s_rnd ^= s_rnd << 25;
   s_rnd ^= s_rnd >> 27;
   return s_rnd * 0x2545F4914F6CDD1DULL;
}

static double nn_uniform( void )      /* (0, 1) */
{
   return ( ( double ) ( nn_rand64() >> 11 ) + 0.5 ) / 9007199254740992.0;
}

static double nn_normal( void )
{
   return sqrt( -2.0 * log( nn_uniform() ) ) * cos( 6.283185307179586 * nn_uniform() );
}

/* ------------------------------------------------------------ matrices

   row-major, C += A * B with the transposes named: nn (A[M,K] B[K,N]),
   nt (A[M,K] B[N,K]), tn (A[K,M] B[K,N]) */

static void gemm_nn( int M, int N, int K, const float * A, const float * B, float * C )
{
   int i, k, j;

   for( i = 0; i < M; i++ )
   {
      float * c = C + ( HB_SIZE ) i * N;
      const float * a = A + ( HB_SIZE ) i * K;
      for( k = 0; k < K; k++ )
      {
         float v = a[ k ];
         const float * b = B + ( HB_SIZE ) k * N;
         if( v != 0.0f )
            for( j = 0; j < N; j++ )
               c[ j ] += v * b[ j ];
      }
   }
}

static void gemm_nt( int M, int N, int K, const float * A, const float * B, float * C )
{
   int i, j, k;

   for( i = 0; i < M; i++ )
   {
      const float * a = A + ( HB_SIZE ) i * K;
      float * c = C + ( HB_SIZE ) i * N;
      for( j = 0; j < N; j++ )
      {
         const float * b = B + ( HB_SIZE ) j * K;
         float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
         for( k = 0; k + 3 < K; k += 4 )
         {
            s0 += a[ k ] * b[ k ];
            s1 += a[ k + 1 ] * b[ k + 1 ];
            s2 += a[ k + 2 ] * b[ k + 2 ];
            s3 += a[ k + 3 ] * b[ k + 3 ];
         }
         for( ; k < K; k++ )
            s0 += a[ k ] * b[ k ];
         c[ j ] += ( s0 + s1 ) + ( s2 + s3 );
      }
   }
}

static void gemm_tn( int M, int N, int K, const float * A, const float * B, float * C )
{
   int k, i, j;

   for( k = 0; k < K; k++ )
   {
      const float * a = A + ( HB_SIZE ) k * M;
      const float * b = B + ( HB_SIZE ) k * N;
      for( i = 0; i < M; i++ )
      {
         float v = a[ i ];
         float * c = C + ( HB_SIZE ) i * N;
         if( v != 0.0f )
            for( j = 0; j < N; j++ )
               c[ j ] += v * b[ j ];
      }
   }
}

/* ------------------------------------------------------------ the model */

enum { L_DENSE = 1, L_CONV, L_POOL, L_RELU, L_TANH, L_SIGMOID, L_FLATTEN, L_DROPOUT };
enum { LOSS_MSE = 1, LOSS_CE, LOSS_BCE };
enum { OPT_SGD = 1, OPT_ADAM };

static const char * const s_layerName[] = { "", "Dense", "Conv2D", "MaxPool", "ReLU", "Tanh",
                                            "Sigmoid", "Flatten", "Dropout" };

typedef struct
{
   int      type;
   int      ic, ih, iw, oc, oh, ow;
   int      k, pad, stride;
   float    p;
   int      nW, nB;
   float *  W, * B, * dW, * dB, * mW, * vW, * mB, * vB;
   const float * in;          /* the input of the last forward pass */
   float *  out, * din;       /* [ cap * size ] */
   float *  col, * dcol;      /* conv: [ ic * k * k * oh * ow ] */
   int *    arg;              /* maxpool: the input index of each output */
   unsigned char * mask;      /* dropout */
   int      cap;
} NNLAYER;

typedef struct
{
   int      nLayers, maxLayers;
   NNLAYER * L;
   int      ic, ih, iw;
   int      loss, opt;
   float    lr, mom, b1, b2, eps, wd;
   long     step;
   int      training;
   float *  dlast;
   int      dlastCap;
} NNMODEL;

typedef struct
{
   int      rows, cols;
   float *  d;
} NNDATA;

#define ISIZE( l )   ( ( l )->ic * ( l )->ih * ( l )->iw )
#define OSIZE( l )   ( ( l )->oc * ( l )->oh * ( l )->ow )

static int model_outsize( const NNMODEL * m )
{
   return m->nLayers ? OSIZE( &m->L[ m->nLayers - 1 ] ) : m->ic * m->ih * m->iw;
}

static int model_insize( const NNMODEL * m )
{
   return m->ic * m->ih * m->iw;
}

static void layer_free( NNLAYER * l )
{
   void * p[ 14 ];
   int i;

   p[ 0 ] = l->W; p[ 1 ] = l->B; p[ 2 ] = l->dW; p[ 3 ] = l->dB;
   p[ 4 ] = l->mW; p[ 5 ] = l->vW; p[ 6 ] = l->mB; p[ 7 ] = l->vB;
   p[ 8 ] = l->out; p[ 9 ] = l->din; p[ 10 ] = l->col; p[ 11 ] = l->dcol;
   p[ 12 ] = l->arg; p[ 13 ] = l->mask;
   for( i = 0; i < 14; i++ )
      if( p[ i ] )
         hb_xfree( p[ i ] );
}

static void model_free( NNMODEL * m )
{
   int i;

   for( i = 0; i < m->nLayers; i++ )
      layer_free( &m->L[ i ] );
   if( m->L )
      hb_xfree( m->L );
   if( m->dlast )
      hb_xfree( m->dlast );
   hb_xfree( m );
}

static NNMODEL * model_new( int c, int h, int w )
{
   NNMODEL * m = ( NNMODEL * ) hb_xgrabz( sizeof( NNMODEL ) );

   m->ic = c;
   m->ih = h;
   m->iw = w;
   m->loss = LOSS_MSE;
   m->opt = OPT_ADAM;
   m->lr = 0.001f;
   m->mom = 0.9f;
   m->b1 = 0.9f;
   m->b2 = 0.999f;
   m->eps = 1e-8f;
   return m;
}

static float * fzero( HB_SIZE n )
{
   return ( float * ) hb_xgrabz( n ? n * sizeof( float ) : sizeof( float ) );
}

/* a new layer on top; its input is the output of the last one */
static NNLAYER * model_add( NNMODEL * m, int type )
{
   NNLAYER * l;

   if( m->nLayers == m->maxLayers )
   {
      m->maxLayers = m->maxLayers ? m->maxLayers * 2 : 8;
      m->L = ( NNLAYER * ) hb_xrealloc( m->L, sizeof( NNLAYER ) * m->maxLayers );
   }
   l = &m->L[ m->nLayers++ ];
   memset( l, 0, sizeof( NNLAYER ) );
   l->type = type;
   if( m->nLayers > 1 )
   {
      NNLAYER * p = l - 1;
      l->ic = p->oc;
      l->ih = p->oh;
      l->iw = p->ow;
   }
   else
   {
      l->ic = m->ic;
      l->ih = m->ih;
      l->iw = m->iw;
   }
   l->oc = l->ic;
   l->oh = l->ih;
   l->ow = l->iw;
   return l;
}

static void layer_params( NNLAYER * l, int nW, int nB, int fanIn )
{
   int i;
   double sd = sqrt( 2.0 / ( fanIn > 0 ? fanIn : 1 ) );   /* He */

   l->nW = nW;
   l->nB = nB;
   l->W = fzero( nW );
   l->B = fzero( nB );
   l->dW = fzero( nW );
   l->dB = fzero( nB );
   l->mW = fzero( nW );
   l->vW = fzero( nW );
   l->mB = fzero( nB );
   l->vB = fzero( nB );
   for( i = 0; i < nW; i++ )
      l->W[ i ] = ( float ) ( nn_normal() * sd );
}

static void layer_dense( NNMODEL * m, int nOut )
{
   NNLAYER * l = model_add( m, L_DENSE );
   int nIn = ISIZE( l );

   l->ic = nIn;
   l->ih = l->iw = 1;
   l->oc = nOut;
   l->oh = l->ow = 1;
   layer_params( l, nOut * nIn, nOut, nIn );
}

static int layer_conv( NNMODEL * m, int nF, int k, int pad, int stride )
{
   NNLAYER * l = model_add( m, L_CONV );

   l->k = k;
   l->pad = pad;
   l->stride = stride;
   l->oc = nF;
   l->oh = ( l->ih + 2 * pad - k ) / stride + 1;
   l->ow = ( l->iw + 2 * pad - k ) / stride + 1;
   if( l->oh < 1 || l->ow < 1 )
   {
      m->nLayers--;
      return 0;
   }
   layer_params( l, nF * l->ic * k * k, nF, l->ic * k * k );
   l->col = fzero( ( HB_SIZE ) l->ic * k * k * l->oh * l->ow );
   l->dcol = fzero( ( HB_SIZE ) l->ic * k * k * l->oh * l->ow );
   return 1;
}

static int layer_pool( NNMODEL * m, int s )
{
   NNLAYER * l = model_add( m, L_POOL );

   l->k = l->stride = s;
   l->oh = l->ih / s;
   l->ow = l->iw / s;
   if( l->oh < 1 || l->ow < 1 )
   {
      m->nLayers--;
      return 0;
   }
   return 1;
}

/* the buffers for a batch of n */
static void layer_reserve( NNLAYER * l, int n )
{
   if( n > l->cap )
   {
      HB_SIZE no = ( HB_SIZE ) n * OSIZE( l ), ni = ( HB_SIZE ) n * ISIZE( l );

      if( l->out )
         hb_xfree( l->out );
      if( l->din )
         hb_xfree( l->din );
      l->out = fzero( no );
      l->din = fzero( ni );
      if( l->type == L_POOL )
      {
         if( l->arg )
            hb_xfree( l->arg );
         l->arg = ( int * ) hb_xgrabz( no * sizeof( int ) + sizeof( int ) );
      }
      if( l->type == L_DROPOUT )
      {
         if( l->mask )
            hb_xfree( l->mask );
         l->mask = ( unsigned char * ) hb_xgrabz( no + 1 );
      }
      l->cap = n;
   }
}

static void im2col( const NNLAYER * l, const float * in, float * col )
{
   int c, ky, kx, oy, ox, P = l->oh * l->ow;

   for( c = 0; c < l->ic; c++ )
      for( ky = 0; ky < l->k; ky++ )
         for( kx = 0; kx < l->k; kx++ )
         {
            float * r = col + ( HB_SIZE ) ( ( c * l->k + ky ) * l->k + kx ) * P;
            const float * ch = in + ( HB_SIZE ) c * l->ih * l->iw;
            for( oy = 0; oy < l->oh; oy++ )
            {
               int iy = oy * l->stride - l->pad + ky;
               for( ox = 0; ox < l->ow; ox++ )
               {
                  int ix = ox * l->stride - l->pad + kx;
                  *r++ = ( iy >= 0 && iy < l->ih && ix >= 0 && ix < l->iw ) ? ch[ iy * l->iw + ix ] : 0.0f;
               }
            }
         }
}

static void col2im( const NNLAYER * l, const float * col, float * in )
{
   int c, ky, kx, oy, ox, P = l->oh * l->ow;

   for( c = 0; c < l->ic; c++ )
      for( ky = 0; ky < l->k; ky++ )
         for( kx = 0; kx < l->k; kx++ )
         {
            const float * r = col + ( HB_SIZE ) ( ( c * l->k + ky ) * l->k + kx ) * P;
            float * ch = in + ( HB_SIZE ) c * l->ih * l->iw;
            for( oy = 0; oy < l->oh; oy++ )
            {
               int iy = oy * l->stride - l->pad + ky;
               for( ox = 0; ox < l->ow; ox++, r++ )
               {
                  int ix = ox * l->stride - l->pad + kx;
                  if( iy >= 0 && iy < l->ih && ix >= 0 && ix < l->iw )
                     ch[ iy * l->iw + ix ] += *r;
               }
            }
         }
}

static void layer_forward( NNLAYER * l, const float * in, int n, int training )
{
   int is = ISIZE( l ), os = OSIZE( l ), b, i;
   HB_SIZE tot = ( HB_SIZE ) n * os;

   layer_reserve( l, n );
   l->in = in;
   switch( l->type )
   {
      case L_DENSE:
         for( b = 0; b < n; b++ )
            memcpy( l->out + ( HB_SIZE ) b * os, l->B, sizeof( float ) * os );
         gemm_nt( n, os, is, in, l->W, l->out );
         break;
      case L_CONV:
      {
         int P = l->oh * l->ow, CKK = l->ic * l->k * l->k, f;
         for( b = 0; b < n; b++ )
         {
            float * o = l->out + ( HB_SIZE ) b * os;
            im2col( l, in + ( HB_SIZE ) b * is, l->col );
            for( f = 0; f < l->oc; f++ )
            {
               float v = l->B[ f ];
               for( i = 0; i < P; i++ )
                  o[ f * P + i ] = v;
            }
            gemm_nn( l->oc, P, CKK, l->W, l->col, o );
         }
         break;
      }
      case L_POOL:
      {
         int c, oy, ox, ky, kx, s = l->stride;
         for( b = 0; b < n; b++ )
         {
            const float * x = in + ( HB_SIZE ) b * is;
            float * o = l->out + ( HB_SIZE ) b * os;
            int * a = l->arg + ( HB_SIZE ) b * os;
            for( c = 0; c < l->oc; c++ )
               for( oy = 0; oy < l->oh; oy++ )
                  for( ox = 0; ox < l->ow; ox++ )
                  {
                     int best = c * l->ih * l->iw + ( oy * s ) * l->iw + ox * s, q;
                     for( ky = 0; ky < s; ky++ )
                        for( kx = 0; kx < s; kx++ )
                        {
                           q = c * l->ih * l->iw + ( oy * s + ky ) * l->iw + ox * s + kx;
                           if( x[ q ] > x[ best ] )
                              best = q;
                        }
                     i = ( c * l->oh + oy ) * l->ow + ox;
                     o[ i ] = x[ best ];
                     a[ i ] = best;
                  }
         }
         break;
      }
      case L_RELU:
         for( i = 0; ( HB_SIZE ) i < tot; i++ )
            l->out[ i ] = in[ i ] > 0 ? in[ i ] : 0;
         break;
      case L_TANH:
         for( i = 0; ( HB_SIZE ) i < tot; i++ )
            l->out[ i ] = ( float ) tanh( in[ i ] );
         break;
      case L_SIGMOID:
         for( i = 0; ( HB_SIZE ) i < tot; i++ )
            l->out[ i ] = ( float ) ( 1.0 / ( 1.0 + exp( -in[ i ] ) ) );
         break;
      case L_DROPOUT:
         if( training && l->p > 0 )
         {
            float sc = 1.0f / ( 1.0f - l->p );
            for( i = 0; ( HB_SIZE ) i < tot; i++ )
            {
               l->mask[ i ] = nn_uniform() >= l->p;
               l->out[ i ] = l->mask[ i ] ? in[ i ] * sc : 0;
            }
         }
         else
            memcpy( l->out, in, sizeof( float ) * tot );
         break;
      default:    /* L_FLATTEN */
         memcpy( l->out, in, sizeof( float ) * tot );
   }
}

/* dout: the gradient of the output; fills l->din and adds to dW, dB */
static void layer_backward( NNLAYER * l, const float * dout, int n, int training )
{
   int is = ISIZE( l ), os = OSIZE( l ), b, i;
   HB_SIZE tot = ( HB_SIZE ) n * os;

   switch( l->type )
   {
      case L_DENSE:
         for( b = 0; b < n; b++ )
            for( i = 0; i < os; i++ )
               l->dB[ i ] += dout[ ( HB_SIZE ) b * os + i ];
         gemm_tn( os, is, n, dout, l->in, l->dW );
         memset( l->din, 0, sizeof( float ) * n * is );
         gemm_nn( n, is, os, dout, l->W, l->din );
         break;
      case L_CONV:
      {
         int P = l->oh * l->ow, CKK = l->ic * l->k * l->k, f;
         memset( l->din, 0, sizeof( float ) * n * is );
         for( b = 0; b < n; b++ )
         {
            const float * d = dout + ( HB_SIZE ) b * os;
            im2col( l, l->in + ( HB_SIZE ) b * is, l->col );
            for( f = 0; f < l->oc; f++ )
            {
               float s = 0;
               for( i = 0; i < P; i++ )
                  s += d[ f * P + i ];
               l->dB[ f ] += s;
            }
            gemm_nt( l->oc, CKK, P, d, l->col, l->dW );
            memset( l->dcol, 0, sizeof( float ) * CKK * P );
            gemm_tn( CKK, P, l->oc, l->W, d, l->dcol );
            col2im( l, l->dcol, l->din + ( HB_SIZE ) b * is );
         }
         break;
      }
      case L_POOL:
         memset( l->din, 0, sizeof( float ) * n * is );
         for( b = 0; b < n; b++ )
            for( i = 0; i < os; i++ )
               l->din[ ( HB_SIZE ) b * is + l->arg[ ( HB_SIZE ) b * os + i ] ] += dout[ ( HB_SIZE ) b * os + i ];
         break;
      case L_RELU:
         for( i = 0; ( HB_SIZE ) i < tot; i++ )
            l->din[ i ] = l->out[ i ] > 0 ? dout[ i ] : 0;
         break;
      case L_TANH:
         for( i = 0; ( HB_SIZE ) i < tot; i++ )
            l->din[ i ] = dout[ i ] * ( 1 - l->out[ i ] * l->out[ i ] );
         break;
      case L_SIGMOID:
         for( i = 0; ( HB_SIZE ) i < tot; i++ )
            l->din[ i ] = dout[ i ] * l->out[ i ] * ( 1 - l->out[ i ] );
         break;
      case L_DROPOUT:
         if( training && l->p > 0 )
         {
            float sc = 1.0f / ( 1.0f - l->p );
            for( i = 0; ( HB_SIZE ) i < tot; i++ )
               l->din[ i ] = l->mask[ i ] ? dout[ i ] * sc : 0;
         }
         else
            memcpy( l->din, dout, sizeof( float ) * tot );
         break;
      default:
         memcpy( l->din, dout, sizeof( float ) * tot );
   }
}

/* the outputs of the last layer (before the activation of the loss) */
static const float * model_forward( NNMODEL * m, const float * x, int n )
{
   int i;
   const float * in = x;

   for( i = 0; i < m->nLayers; i++ )
   {
      layer_forward( &m->L[ i ], in, n, m->training );
      in = m->L[ i ].out;
   }
   return in;
}

/* the activation of the loss in place: softmax rows, sigmoid */
static void model_activate( const NNMODEL * m, float * z, int n )
{
   int os = model_outsize( m ), b, j;

   if( m->loss == LOSS_CE )
      for( b = 0; b < n; b++ )
      {
         float * r = z + ( HB_SIZE ) b * os, mx = r[ 0 ];
         double s = 0;
         for( j = 1; j < os; j++ )
            if( r[ j ] > mx )
               mx = r[ j ];
         for( j = 0; j < os; j++ )
         {
            r[ j ] = ( float ) exp( r[ j ] - mx );
            s += r[ j ];
         }
         for( j = 0; j < os; j++ )
            r[ j ] = ( float ) ( r[ j ] / s );
      }
   else if( m->loss == LOSS_BCE )
      for( j = 0; ( HB_SIZE ) j < ( HB_SIZE ) n * os; j++ )
         z[ j ] = ( float ) ( 1.0 / ( 1.0 + exp( -z[ j ] ) ) );
}

/* the loss of the batch; grad (optional): its gradient by the last outputs */
static double model_loss( NNMODEL * m, const float * z, const float * y, int n, float * grad )
{
   int os = model_outsize( m ), j;
   HB_SIZE tot = ( HB_SIZE ) n * os, i;
   double loss = 0;
   float * p;

   if( m->dlastCap < ( int ) tot )
   {
      if( m->dlast )
         hb_xfree( m->dlast );
      m->dlast = fzero( tot );
      m->dlastCap = ( int ) tot;
   }
   p = m->dlast;
   memcpy( p, z, sizeof( float ) * tot );
   model_activate( m, p, n );
   for( i = 0; i < tot; i++ )
   {
      double t = y[ i ], q = p[ i ];
      if( m->loss == LOSS_MSE )
         loss += ( q - t ) * ( q - t );
      else if( m->loss == LOSS_CE )
      {
         if( t > 0 )
            loss -= t * log( q > 1e-12 ? q : 1e-12 );
      }
      else
         loss -= t * log( q > 1e-12 ? q : 1e-12 ) + ( 1 - t ) * log( 1 - q > 1e-12 ? 1 - q : 1e-12 );
   }
   loss /= m->loss == LOSS_CE ? n : ( double ) tot;
   if( grad )
   {
      double sc = m->loss == LOSS_CE ? 1.0 / n : m->loss == LOSS_MSE ? 2.0 / tot : 1.0 / tot;
      for( i = 0; i < tot; i++ )
         grad[ i ] = ( float ) ( ( p[ i ] - y[ i ] ) * sc );
   }
   HB_SYMBOL_UNUSED( j );
   return loss;
}

static void model_zero_grad( NNMODEL * m )
{
   int i;

   for( i = 0; i < m->nLayers; i++ )
   {
      NNLAYER * l = &m->L[ i ];
      if( l->nW )
      {
         memset( l->dW, 0, sizeof( float ) * l->nW );
         memset( l->dB, 0, sizeof( float ) * l->nB );
      }
   }
}

/* forward, loss, backward: the gradients of the batch in dW, dB */
static double model_grad( NNMODEL * m, const float * x, const float * y, int n )
{
   const float * z;
   float * g;
   double loss;
   int i, os = model_outsize( m );

   model_zero_grad( m );
   z = model_forward( m, x, n );
   g = fzero( ( HB_SIZE ) n * os );
   loss = model_loss( m, z, y, n, g );
   /* the gradient of a layer's output is the din of the layer above */
   for( i = m->nLayers - 1; i >= 0; i-- )
      layer_backward( &m->L[ i ], i == m->nLayers - 1 ? g : m->L[ i + 1 ].din, n, m->training );
   hb_xfree( g );
   return loss;
}

static void update( NNMODEL * m, float * w, float * dw, float * mw, float * vw, int cnt, int decay )
{
   int i;
   float lr = m->lr, wd = decay ? m->wd : 0;

   if( m->opt == OPT_SGD )
      for( i = 0; i < cnt; i++ )
      {
         mw[ i ] = m->mom * mw[ i ] + dw[ i ] + wd * w[ i ];
         w[ i ] -= lr * mw[ i ];
      }
   else
   {
      double c1 = 1.0 - pow( m->b1, ( double ) m->step ), c2 = 1.0 - pow( m->b2, ( double ) m->step );
      for( i = 0; i < cnt; i++ )
      {
         float g = dw[ i ];
         mw[ i ] = m->b1 * mw[ i ] + ( 1 - m->b1 ) * g;
         vw[ i ] = m->b2 * vw[ i ] + ( 1 - m->b2 ) * g * g;
         w[ i ] -= ( float ) ( lr * ( ( mw[ i ] / c1 ) / ( sqrt( vw[ i ] / c2 ) + m->eps ) + wd * w[ i ] ) );
      }
   }
}

static double model_train( NNMODEL * m, const float * x, const float * y, int n )
{
   double loss;
   int i;

   m->training = 1;
   loss = model_grad( m, x, y, n );
   m->training = 0;
   m->step++;
   for( i = 0; i < m->nLayers; i++ )
   {
      NNLAYER * l = &m->L[ i ];
      if( l->nW )
      {
         update( m, l->W, l->dW, l->mW, l->vW, l->nW, 1 );
         update( m, l->B, l->dB, l->mB, l->vB, l->nB, 0 );
      }
   }
   return loss;
}

/* ------------------------------------------------------------ Harbour: handles */

static HB_GARBAGE_FUNC( nn_model_release )
{
   NNMODEL ** pm = ( NNMODEL ** ) Cargo;

   if( *pm )
   {
      model_free( *pm );
      *pm = NULL;
   }
}

static const HB_GC_FUNCS s_gcModel = { nn_model_release, hb_gcDummyMark };

static HB_GARBAGE_FUNC( nn_data_release )
{
   NNDATA ** pd = ( NNDATA ** ) Cargo;

   if( *pd )
   {
      if( ( *pd )->d )
         hb_xfree( ( *pd )->d );
      hb_xfree( *pd );
      *pd = NULL;
   }
}

static const HB_GC_FUNCS s_gcData = { nn_data_release, hb_gcDummyMark };

static NNMODEL * nn_model( int i )
{
   NNMODEL ** pm = ( NNMODEL ** ) hb_parptrGC( &s_gcModel, i );

   if( pm && *pm )
      return *pm;
   hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: not a model", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
   return NULL;
}

static void nn_retmodel( NNMODEL * m )
{
   NNMODEL ** pm = ( NNMODEL ** ) hb_gcAllocate( sizeof( NNMODEL * ), &s_gcModel );

   *pm = m;
   hb_retptrGC( pm );
}

static NNDATA * data_new( int rows, int cols )
{
   NNDATA * d = ( NNDATA * ) hb_xgrabz( sizeof( NNDATA ) );

   d->rows = rows;
   d->cols = cols;
   d->d = fzero( ( HB_SIZE ) rows * cols );
   return d;
}

static void data_free( NNDATA * d )
{
   hb_xfree( d->d );
   hb_xfree( d );
}

static void nn_retdata( NNDATA * d )
{
   NNDATA ** pd = ( NNDATA ** ) hb_gcAllocate( sizeof( NNDATA * ), &s_gcData );

   *pd = d;
   hb_retptrGC( pd );
}

/* a row of numbers, or rows of them, as data; NULL when not */
static NNDATA * data_from_array( PHB_ITEM a )
{
   HB_SIZE n = hb_arrayLen( a ), i, j, cols;
   NNDATA * d;

   if( n == 0 )
      return NULL;
   if( hb_arrayGetType( a, 1 ) & HB_IT_NUMERIC )
   {
      d = data_new( 1, ( int ) n );
      for( j = 0; j < n; j++ )
         d->d[ j ] = ( float ) hb_arrayGetND( a, j + 1 );
      return d;
   }
   if( !( hb_arrayGetType( a, 1 ) & HB_IT_ARRAY ) )
      return NULL;
   cols = hb_arrayLen( hb_arrayGetItemPtr( a, 1 ) );
   d = data_new( ( int ) n, ( int ) cols );
   for( i = 0; i < n; i++ )
   {
      PHB_ITEM r = hb_arrayGetItemPtr( a, i + 1 );
      if( ! HB_IS_ARRAY( r ) || hb_arrayLen( r ) != cols )
      {
         data_free( d );
         return NULL;
      }
      for( j = 0; j < cols; j++ )
         d->d[ i * cols + j ] = ( float ) hb_arrayGetND( r, j + 1 );
   }
   return d;
}

/* parameter i: a data handle or an array; *pTmp set when made here */
static NNDATA * nn_data( int i, NNDATA ** pTmp )
{
   NNDATA ** pd = ( NNDATA ** ) hb_parptrGC( &s_gcData, i );

   *pTmp = NULL;
   if( pd && *pd )
      return *pd;
   if( HB_ISARRAY( i ) && ( *pTmp = data_from_array( hb_param( i, HB_IT_ARRAY ) ) ) != NULL )
      return *pTmp;
   hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: not data (NN_DATA() or an array of rows)", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
   return NULL;
}

static void nn_done( NNDATA * tmp )
{
   if( tmp )
      data_free( tmp );
}

static PHB_ITEM row_array( const float * r, int cols )
{
   PHB_ITEM a = hb_itemArrayNew( cols );
   int j;

   for( j = 0; j < cols; j++ )
      hb_arraySetND( a, j + 1, r[ j ] );
   return a;
}

/* ------------------------------------------------------------ Harbour: model */

HB_FUNC( NN_SEED )
{
   s_rnd = ( HB_U64 ) hb_parnint( 1 ) * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
   nn_rand64();
}

HB_FUNC( NN_MODEL )
{
   int c = 1, h = 1, w = 1;

   if( HB_ISARRAY( 1 ) )
   {
      PHB_ITEM a = hb_param( 1, HB_IT_ARRAY );
      c = hb_arrayGetNI( a, 1 );
      h = hb_arrayLen( a ) >= 2 ? hb_arrayGetNI( a, 2 ) : 1;
      w = hb_arrayLen( a ) >= 3 ? hb_arrayGetNI( a, 3 ) : 1;
   }
   else
      c = hb_parni( 1 );
   if( c < 1 || h < 1 || w < 1 )
   {
      hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: input shape", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
      return;
   }
   nn_retmodel( model_new( c, h, w ) );
}

static void ret_self( void )
{
   hb_itemReturn( hb_param( 1, HB_IT_ANY ) );
}

static void bad_layer( void )
{
   hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: the layer does not fit the input", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
}

HB_FUNC( NN_DENSE )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      if( hb_parni( 2 ) < 1 )
         bad_layer();
      else
      {
         layer_dense( m, hb_parni( 2 ) );
         ret_self();
      }
   }
}

HB_FUNC( NN_CONV2D )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      int k = hb_parnidef( 3, 3 );
      if( hb_parni( 2 ) < 1 || k < 1 || ! layer_conv( m, hb_parni( 2 ), k, hb_parnidef( 4, k / 2 ), hb_parnidef( 5, 1 ) ) )
         bad_layer();
      else
         ret_self();
   }
}

HB_FUNC( NN_MAXPOOL )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      if( ! layer_pool( m, hb_parnidef( 2, 2 ) ) )
         bad_layer();
      else
         ret_self();
   }
}

static void simple_layer( int type )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      NNLAYER * l = model_add( m, type );
      if( type == L_FLATTEN )
      {
         l->oc = ISIZE( l );
         l->oh = l->ow = 1;
      }
      else if( type == L_DROPOUT )
         l->p = ( float ) hb_parnd( 2 );
      ret_self();
   }
}

HB_FUNC( NN_RELU )    { simple_layer( L_RELU ); }
HB_FUNC( NN_TANH )    { simple_layer( L_TANH ); }
HB_FUNC( NN_SIGMOID ) { simple_layer( L_SIGMOID ); }
HB_FUNC( NN_FLATTEN ) { simple_layer( L_FLATTEN ); }
HB_FUNC( NN_DROPOUT ) { simple_layer( L_DROPOUT ); }

HB_FUNC( NN_COMPILE )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      const char * cLoss = hb_parcx( 2 ), * cOpt = hb_parc( 3 );

      if( hb_stricmp( cLoss, "mse" ) == 0 )
         m->loss = LOSS_MSE;
      else if( hb_stricmp( cLoss, "crossentropy" ) == 0 )
         m->loss = LOSS_CE;
      else if( hb_stricmp( cLoss, "binary" ) == 0 )
         m->loss = LOSS_BCE;
      else
      {
         hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: loss mse, crossentropy or binary", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
         return;
      }
      if( cOpt == NULL || hb_stricmp( cOpt, "adam" ) == 0 )
         m->opt = OPT_ADAM;
      else if( hb_stricmp( cOpt, "sgd" ) == 0 )
         m->opt = OPT_SGD;
      else
      {
         hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: optimizer sgd or adam", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
         return;
      }
      m->lr = HB_ISNUM( 4 ) ? ( float ) hb_parnd( 4 ) : ( m->opt == OPT_ADAM ? 0.001f : 0.01f );
      if( HB_ISNUM( 5 ) )
      {
         if( m->opt == OPT_SGD )
            m->mom = ( float ) hb_parnd( 5 );
         else
            m->b1 = ( float ) hb_parnd( 5 );
      }
      m->wd = ( float ) hb_parnd( 6 );
      m->step = 0;
      ret_self();
   }
}

HB_FUNC( NN_SETRATE )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      hb_retnd( m->lr );
      if( HB_ISNUM( 2 ) )
         m->lr = ( float ) hb_parnd( 2 );
   }
}

static int check_xy( const NNMODEL * m, const NNDATA * x, const NNDATA * y )
{
   if( m->nLayers == 0 || x->cols != model_insize( m ) || ( y && ( y->cols != model_outsize( m ) || y->rows != x->rows ) ) )
   {
      char buf[ 160 ];
      hb_snprintf( buf, sizeof( buf ), "hbnn: data %dx%d / %dx%d, the model takes %d and gives %d",
                   x->rows, x->cols, y ? y->rows : 0, y ? y->cols : 0, model_insize( m ), model_outsize( m ) );
      hb_errRT_BASE_SubstR( EG_ARG, 3012, buf, HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
      return 0;
   }
   return 1;
}

HB_FUNC( NN_TRAINBATCH )
{
   NNMODEL * m = nn_model( 1 );
   NNDATA * tx, * ty, * x, * y;

   if( m && ( x = nn_data( 2, &tx ) ) != NULL )
   {
      if( ( y = nn_data( 3, &ty ) ) != NULL )
      {
         if( check_xy( m, x, y ) )
            hb_retnd( model_train( m, x->d, y->d, x->rows ) );
         nn_done( ty );
      }
      nn_done( tx );
   }
}

HB_FUNC( NN_FIT )
{
   NNMODEL * m = nn_model( 1 );
   NNDATA * tx, * ty, * x, * y;

   if( m && ( x = nn_data( 2, &tx ) ) != NULL )
   {
      if( ( y = nn_data( 3, &ty ) ) != NULL )
      {
         if( check_xy( m, x, y ) )
         {
            int nEpochs = hb_parnidef( 4, 1 ), nBatch = hb_parnidef( 5, 32 ), e, i, k, rows = x->rows;
            int * idx = ( int * ) hb_xgrab( sizeof( int ) * rows );
            float * xb, * yb;
            PHB_ITEM aLoss = hb_itemArrayNew( 0 ), bEpoch = hb_param( 6, HB_IT_BLOCK );

            if( nBatch < 1 )
               nBatch = 1;
            if( nBatch > rows )
               nBatch = rows;
            xb = fzero( ( HB_SIZE ) nBatch * x->cols );
            yb = fzero( ( HB_SIZE ) nBatch * y->cols );
            for( i = 0; i < rows; i++ )
               idx[ i ] = i;
            for( e = 1; e <= nEpochs; e++ )
            {
               double tot = 0;
               int nb = 0;
               for( i = rows - 1; i > 0; i-- )
               {
                  int j = ( int ) ( nn_rand64() % ( HB_U64 ) ( i + 1 ) ), t = idx[ i ];
                  idx[ i ] = idx[ j ];
                  idx[ j ] = t;
               }
               for( i = 0; i < rows; i += nBatch )
               {
                  int n = rows - i < nBatch ? rows - i : nBatch;
                  for( k = 0; k < n; k++ )
                  {
                     memcpy( xb + ( HB_SIZE ) k * x->cols, x->d + ( HB_SIZE ) idx[ i + k ] * x->cols, sizeof( float ) * x->cols );
                     memcpy( yb + ( HB_SIZE ) k * y->cols, y->d + ( HB_SIZE ) idx[ i + k ] * y->cols, sizeof( float ) * y->cols );
                  }
                  tot += model_train( m, xb, yb, n ) * n;
                  nb += n;
               }
               {
                  PHB_ITEM v = hb_itemPutND( NULL, tot / nb );
                  hb_arrayAdd( aLoss, v );
                  if( bEpoch )
                  {
                     PHB_ITEM pE = hb_itemPutNI( NULL, e ), r;
                     r = hb_vmEvalBlockV( bEpoch, 2, pE, v );
                     hb_itemRelease( pE );
                     if( r && HB_IS_LOGICAL( r ) && ! hb_itemGetL( r ) )
                        e = nEpochs + 1;
                  }
                  hb_itemRelease( v );
               }
               if( hb_vmRequestQuery() )
                  break;
            }
            hb_xfree( xb );
            hb_xfree( yb );
            hb_xfree( idx );
            hb_itemReturnRelease( aLoss );
         }
         nn_done( ty );
      }
      nn_done( tx );
   }
}

/* the activated outputs of all rows: [ rows * outsize ] */
static float * model_predict( NNMODEL * m, const NNDATA * x )
{
   int os = model_outsize( m ), i, n, chunk = 256;
   float * out = fzero( ( HB_SIZE ) x->rows * os );

   m->training = 0;
   for( i = 0; i < x->rows; i += chunk )
   {
      const float * z;
      n = x->rows - i < chunk ? x->rows - i : chunk;
      z = model_forward( m, x->d + ( HB_SIZE ) i * x->cols, n );
      memcpy( out + ( HB_SIZE ) i * os, z, sizeof( float ) * n * os );
      model_activate( m, out + ( HB_SIZE ) i * os, n );
   }
   return out;
}

HB_FUNC( NN_PREDICT )
{
   NNMODEL * m = nn_model( 1 );
   NNDATA * tx, * x;

   if( m && ( x = nn_data( 2, &tx ) ) != NULL )
   {
      if( check_xy( m, x, NULL ) )
      {
         int os = model_outsize( m ), i;
         float * out = model_predict( m, x );
         int lRow = HB_ISARRAY( 2 ) && ( hb_arrayGetType( hb_param( 2, HB_IT_ARRAY ), 1 ) & HB_IT_NUMERIC );

         if( lRow )
            hb_itemReturnRelease( row_array( out, os ) );
         else
         {
            PHB_ITEM a = hb_itemArrayNew( x->rows );
            for( i = 0; i < x->rows; i++ )
            {
               PHB_ITEM r = row_array( out + ( HB_SIZE ) i * os, os );
               hb_arraySetForward( a, i + 1, r );
               hb_itemRelease( r );
            }
            hb_itemReturnRelease( a );
         }
         hb_xfree( out );
      }
      nn_done( tx );
   }
}

HB_FUNC( NN_EVALUATE )
{
   NNMODEL * m = nn_model( 1 );
   NNDATA * tx, * ty, * x, * y;

   if( m && ( x = nn_data( 2, &tx ) ) != NULL )
   {
      if( ( y = nn_data( 3, &ty ) ) != NULL )
      {
         if( check_xy( m, x, y ) )
         {
            int os = model_outsize( m ), i, j, ok = 0, chunk = 256, n;
            double loss = 0;
            PHB_ITEM a = hb_itemArrayNew( 2 );

            m->training = 0;
            for( i = 0; i < x->rows; i += chunk )
            {
               n = x->rows - i < chunk ? x->rows - i : chunk;
               loss += model_loss( m, model_forward( m, x->d + ( HB_SIZE ) i * x->cols, n ),
                                   y->d + ( HB_SIZE ) i * os, n, NULL ) * n;
               /* m->dlast: the activated outputs */
               for( j = 0; j < n; j++ )
               {
                  const float * p = m->dlast + ( HB_SIZE ) j * os, * t = y->d + ( HB_SIZE ) ( i + j ) * os;
                  if( os > 1 )
                  {
                     int k, bp = 0, bt = 0;
                     for( k = 1; k < os; k++ )
                     {
                        if( p[ k ] > p[ bp ] ) bp = k;
                        if( t[ k ] > t[ bt ] ) bt = k;
                     }
                     ok += bp == bt;
                  }
                  else
                     ok += ( p[ 0 ] > 0.5f ) == ( t[ 0 ] > 0.5f );
               }
            }
            hb_arraySetND( a, 1, loss / x->rows );
            hb_arraySetND( a, 2, ( double ) ok / x->rows );
            hb_itemReturnRelease( a );
         }
         nn_done( ty );
      }
      nn_done( tx );
   }
}

HB_FUNC( NN_PARAMS )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      HB_MAXINT n = 0;
      int i;
      for( i = 0; i < m->nLayers; i++ )
         n += m->L[ i ].nW + m->L[ i ].nB;
      hb_retnint( n );
   }
}

HB_FUNC( NN_SUMMARY )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      char line[ 200 ];
      HB_MAXINT tot = 0;
      int i;
      char * s = ( char * ) hb_xgrabz( 200 * ( m->nLayers + 4 ) );

      hb_snprintf( line, sizeof( line ), "input %d x %d x %d\n", m->ic, m->ih, m->iw );
      hb_strncat( s, line, 200 * ( m->nLayers + 4 ) - 1 );
      for( i = 0; i < m->nLayers; i++ )
      {
         NNLAYER * l = &m->L[ i ];
         tot += l->nW + l->nB;
         hb_snprintf( line, sizeof( line ), "%2d %-8s -> %4d x %3d x %3d  %9d params\n", i + 1,
                      s_layerName[ l->type ], l->oc, l->oh, l->ow, l->nW + l->nB );
         hb_strncat( s, line, 200 * ( m->nLayers + 4 ) - 1 );
      }
      hb_snprintf( line, sizeof( line ), "total %" PFHL "d params, loss %s, %s rate %g",
                   tot, m->loss == LOSS_MSE ? "mse" : m->loss == LOSS_CE ? "crossentropy" : "binary",
                   m->opt == OPT_SGD ? "sgd" : "adam", ( double ) m->lr );
      hb_strncat( s, line, 200 * ( m->nLayers + 4 ) - 1 );
      hb_retc_buffer( s );
   }
}

/* ------------------------------------------------------------ C callers

   Another library (hbgo) can call a model from C without linking hbnn:
   NN_PREDICTOR( h ) gives { pFunc, pModel, hModel, nIn, nOut }, pFunc is

      int func( void * pModel, const float * x, int nRows, float * out )

   x: nRows * nIn, out: nRows * nOut (activated: probabilities); returns
   nOut, or 0 when the model is gone. Keep hModel (the third element) while
   the pointers are used. */

static int nn_c_predict( void * pModel, const float * x, int nRows, float * out )
{
   NNMODEL ** pm = ( NNMODEL ** ) pModel;
   NNMODEL * m = pm ? *pm : NULL;
   int os, i, n, chunk = 256;

   if( ! m || m->nLayers == 0 )
      return 0;
   os = model_outsize( m );
   m->training = 0;
   for( i = 0; i < nRows; i += chunk )
   {
      n = nRows - i < chunk ? nRows - i : chunk;
      memcpy( out + ( HB_SIZE ) i * os, model_forward( m, x + ( HB_SIZE ) i * model_insize( m ), n ),
              sizeof( float ) * n * os );
      model_activate( m, out + ( HB_SIZE ) i * os, n );
   }
   return os;
}

HB_FUNC( NN_PREDICTOR )
{
   NNMODEL ** pm = ( NNMODEL ** ) hb_parptrGC( &s_gcModel, 1 );

   if( pm && *pm && ( *pm )->nLayers > 0 )
   {
      PHB_ITEM a = hb_itemArrayNew( 5 );
      hb_arraySetPtr( a, 1, ( void * ) nn_c_predict );
      hb_arraySetPtr( a, 2, ( void * ) pm );
      hb_arraySet( a, 3, hb_param( 1, HB_IT_ANY ) );
      hb_arraySetNI( a, 4, model_insize( *pm ) );
      hb_arraySetNI( a, 5, model_outsize( *pm ) );
      hb_itemReturnRelease( a );
   }
   else
      hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: not a model with layers", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
}

/* ------------------------------------------------------------ files */

#define NN_MAGIC  "HBNN0001"

HB_FUNC( NN_SAVE )
{
   NNMODEL * m = nn_model( 1 );

   if( m )
   {
      FILE * f = hb_fopen( hb_parcx( 2 ), "wb" );
      int ok = 0, i;

      if( f )
      {
         int hdr[ 6 ];
         float opt[ 7 ];

         hdr[ 0 ] = m->ic; hdr[ 1 ] = m->ih; hdr[ 2 ] = m->iw;
         hdr[ 3 ] = m->loss; hdr[ 4 ] = m->opt; hdr[ 5 ] = m->nLayers;
         opt[ 0 ] = m->lr; opt[ 1 ] = m->mom; opt[ 2 ] = m->b1; opt[ 3 ] = m->b2;
         opt[ 4 ] = m->eps; opt[ 5 ] = m->wd; opt[ 6 ] = 0;
         ok = fwrite( NN_MAGIC, 1, 8, f ) == 8 && fwrite( hdr, sizeof( hdr ), 1, f ) == 1 &&
              fwrite( opt, sizeof( opt ), 1, f ) == 1;
         for( i = 0; ok && i < m->nLayers; i++ )
         {
            NNLAYER * l = &m->L[ i ];
            int lh[ 6 ];
            lh[ 0 ] = l->type; lh[ 1 ] = l->oc; lh[ 2 ] = l->k; lh[ 3 ] = l->pad; lh[ 4 ] = l->stride;
            lh[ 5 ] = ( int ) ( l->p * 1000000.0f + 0.5f );
            ok = fwrite( lh, sizeof( lh ), 1, f ) == 1;
            if( ok && l->nW )
               ok = fwrite( l->W, sizeof( float ), l->nW, f ) == ( size_t ) l->nW &&
                    fwrite( l->B, sizeof( float ), l->nB, f ) == ( size_t ) l->nB;
         }
         ok = fclose( f ) == 0 && ok;
      }
      hb_retl( ok );
   }
}

HB_FUNC( NN_LOAD )
{
   FILE * f = hb_fopen( hb_parcx( 1 ), "rb" );
   NNMODEL * m = NULL;

   if( f )
   {
      char magic[ 8 ];
      int hdr[ 6 ], i, ok;
      float opt[ 7 ];

      ok = fread( magic, 1, 8, f ) == 8 && memcmp( magic, NN_MAGIC, 8 ) == 0 &&
           fread( hdr, sizeof( hdr ), 1, f ) == 1 && fread( opt, sizeof( opt ), 1, f ) == 1 &&
           hdr[ 0 ] > 0 && hdr[ 1 ] > 0 && hdr[ 2 ] > 0 && hdr[ 5 ] >= 0 && hdr[ 5 ] < 10000;
      if( ok )
      {
         m = model_new( hdr[ 0 ], hdr[ 1 ], hdr[ 2 ] );
         m->loss = hdr[ 3 ];
         m->opt = hdr[ 4 ];
         m->lr = opt[ 0 ]; m->mom = opt[ 1 ]; m->b1 = opt[ 2 ]; m->b2 = opt[ 3 ];
         m->eps = opt[ 4 ]; m->wd = opt[ 5 ];
         for( i = 0; ok && i < hdr[ 5 ]; i++ )
         {
            int lh[ 6 ];
            NNLAYER * l;
            ok = fread( lh, sizeof( lh ), 1, f ) == 1;
            if( ! ok )
               break;
            switch( lh[ 0 ] )
            {
               case L_DENSE:   layer_dense( m, lh[ 1 ] ); break;
               case L_CONV:    ok = layer_conv( m, lh[ 1 ], lh[ 2 ], lh[ 3 ], lh[ 4 ] ); break;
               case L_POOL:    ok = layer_pool( m, lh[ 4 ] ); break;
               case L_RELU: case L_TANH: case L_SIGMOID: case L_DROPOUT:
                  l = model_add( m, lh[ 0 ] );
                  l->p = lh[ 5 ] / 1000000.0f;
                  break;
               case L_FLATTEN:
                  l = model_add( m, L_FLATTEN );
                  l->oc = ISIZE( l );
                  l->oh = l->ow = 1;
                  break;
               default:
                  ok = 0;
            }
            if( ok && m->L[ m->nLayers - 1 ].nW )
            {
               l = &m->L[ m->nLayers - 1 ];
               ok = fread( l->W, sizeof( float ), l->nW, f ) == ( size_t ) l->nW &&
                    fread( l->B, sizeof( float ), l->nB, f ) == ( size_t ) l->nB;
            }
         }
         if( ! ok )
         {
            model_free( m );
            m = NULL;
         }
      }
      fclose( f );
   }
   if( m )
      nn_retmodel( m );
   else
      hb_ret();
}

/* ------------------------------------------------------------ Harbour: data */

HB_FUNC( NN_DATA )
{
   NNDATA * d = NULL;

   if( HB_ISARRAY( 1 ) )
      d = data_from_array( hb_param( 1, HB_IT_ARRAY ) );
   else if( HB_ISCHAR( 1 ) && hb_parni( 2 ) > 0 )
   {
      int cols = hb_parni( 2 );
      HB_SIZE nf = hb_parclen( 1 ) / sizeof( float );
      if( nf % cols == 0 )
      {
         d = data_new( ( int ) ( nf / cols ), cols );
         memcpy( d->d, hb_parc( 1 ), nf * sizeof( float ) );
      }
   }
   if( d )
      nn_retdata( d );
   else
      hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: rows of numbers, or float32 bytes and nCols", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
}

HB_FUNC( NN_DATABYTES )
{
   const unsigned char * c = ( const unsigned char * ) hb_parc( 1 );
   int cols = hb_parni( 2 );

   if( c && cols > 0 && hb_parclen( 1 ) % cols == 0 )
   {
      HB_SIZE n = hb_parclen( 1 ), i;
      float sc = HB_ISNUM( 3 ) ? ( float ) hb_parnd( 3 ) : 1.0f;
      NNDATA * d = data_new( ( int ) ( n / cols ), cols );
      for( i = 0; i < n; i++ )
         d->d[ i ] = c[ i ] * sc;
      nn_retdata( d );
   }
   else
      hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: bytes and nCols", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
}

HB_FUNC( NN_DATAONEHOT )
{
   int k = hb_parni( 2 );
   HB_SIZE n, i;
   NNDATA * d;

   if( k < 1 || !( HB_ISARRAY( 1 ) || HB_ISCHAR( 1 ) ) )
   {
      hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: classes and nClasses", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
      return;
   }
   n = HB_ISARRAY( 1 ) ? hb_arrayLen( hb_param( 1, HB_IT_ARRAY ) ) : hb_parclen( 1 );
   d = data_new( ( int ) n, k );
   for( i = 0; i < n; i++ )
   {
      int c = HB_ISARRAY( 1 ) ? hb_arrayGetNI( hb_param( 1, HB_IT_ARRAY ), i + 1 ) :
              ( ( const unsigned char * ) hb_parc( 1 ) )[ i ];
      if( c >= 0 && c < k )
         d->d[ i * k + c ] = 1.0f;
   }
   nn_retdata( d );
}

static NNDATA * data_param( int i )
{
   NNDATA ** pd = ( NNDATA ** ) hb_parptrGC( &s_gcData, i );

   if( pd && *pd )
      return *pd;
   hb_errRT_BASE_SubstR( EG_ARG, 3012, "hbnn: not data", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
   return NULL;
}

HB_FUNC( NN_DATAROWS )
{
   NNDATA * d = data_param( 1 );

   if( d )
      hb_retni( d->rows );
}

HB_FUNC( NN_DATACOLS )
{
   NNDATA * d = data_param( 1 );

   if( d )
      hb_retni( d->cols );
}

HB_FUNC( NN_DATAROW )
{
   NNDATA * d = data_param( 1 );

   if( d )
   {
      int r = hb_parni( 2 );
      if( r >= 1 && r <= d->rows )
         hb_itemReturnRelease( row_array( d->d + ( HB_SIZE ) ( r - 1 ) * d->cols, d->cols ) );
      else
         hb_ret();
   }
}

HB_FUNC( NN_DATASLICE )
{
   NNDATA * d = data_param( 1 );

   if( d )
   {
      int from = hb_parnidef( 2, 1 ), cnt = hb_parnidef( 3, d->rows - from + 1 );
      NNDATA * s;
      if( from < 1 )
         from = 1;
      if( cnt > d->rows - from + 1 )
         cnt = d->rows - from + 1;
      if( cnt < 0 )
         cnt = 0;
      s = data_new( cnt, d->cols );
      memcpy( s->d, d->d + ( HB_SIZE ) ( from - 1 ) * d->cols, sizeof( float ) * cnt * d->cols );
      nn_retdata( s );
   }
}

HB_FUNC( NN_DATAFLOATS )
{
   NNDATA * d = data_param( 1 );

   if( d )
      hb_retclen( ( const char * ) d->d, sizeof( float ) * d->rows * d->cols );
}

/* ------------------------------------------------------------ tests */

/* the analytic gradients against numeric ones, for 24 weights of each
   layer: the largest of the layers' median relative errors (with lPerLayer
   an array of them) */
HB_FUNC( NN_GRADCHECK )
{
   NNMODEL * m = nn_model( 1 );
   NNDATA * tx, * ty, * x, * y;

   if( m && ( x = nn_data( 2, &tx ) ) != NULL )
   {
      if( ( y = nn_data( 3, &ty ) ) != NULL )
      {
         if( check_xy( m, x, y ) )
         {
            double worst = 0, lworst;
            int i, t, lPer = hb_parl( 4 );
            PHB_ITEM aPer = hb_itemArrayNew( m->nLayers );

            m->training = 0;
            model_grad( m, x->d, y->d, x->rows );
            for( i = 0; i < m->nLayers; i++ )
            {
               NNLAYER * l = &m->L[ i ];
               double errs[ 24 ];
               int nErr = 0;
               lworst = 0;
               for( t = 0; t < 2 * 12 && l->nW; t++ )
               {
                  int bias = t >= 12, cnt = bias ? l->nB : l->nW;
                  int j = ( int ) ( nn_rand64() % ( HB_U64 ) cnt );
                  float * w = bias ? l->B : l->W, save = w[ j ];
                  double ana = bias ? l->dB[ j ] : l->dW[ j ], num, lp, lm, e = 1e-3, err;

                  w[ j ] = ( float ) ( save + e );
                  lp = model_loss( m, model_forward( m, x->d, x->rows ), y->d, x->rows, NULL );
                  w[ j ] = ( float ) ( save - e );
                  lm = model_loss( m, model_forward( m, x->d, x->rows ), y->d, x->rows, NULL );
                  w[ j ] = save;
                  num = ( lp - lm ) / ( 2 * e );
                  err = fabs( num - ana ) / ( fabs( num ) + fabs( ana ) + 1e-3 );
                  errs[ nErr++ ] = err;
               }
               /* the median: a MaxPool or ReLU switching under the step
                  spoils one sample; a wrong derivative spoils them all */
               if( nErr > 0 )
               {
                  int a, c;
                  for( a = 1; a < nErr; a++ )
                     for( c = a; c > 0 && errs[ c - 1 ] > errs[ c ]; c-- )
                     {
                        double tmp = errs[ c ];
                        errs[ c ] = errs[ c - 1 ];
                        errs[ c - 1 ] = tmp;
                     }
                  lworst = errs[ nErr / 2 ];
               }
               hb_arraySetND( aPer, i + 1, lworst );
               if( lworst > worst )
                  worst = lworst;
            }
            if( lPer )
               hb_itemReturnRelease( aPer );
            else
            {
               hb_itemRelease( aPer );
               hb_retnd( worst );
            }
         }
         nn_done( ty );
      }
      nn_done( tx );
   }
}
