// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef FLOAT32_H
#define FLOAT32_H

#include <stddef.h>
#include <stdint.h>

// Floats of 32 bits, and what the layers of the model compute with them
// between one product of matrices and the next (nvfp4.h). Every result is
// defined to the bit and computed in integers, on the bits of the floats:
// every machine returns the same bytes.
//
// A float is taken as zero or as a number with a whole mantissa of 24
// bits. One whose exponent field is zero counts as zero, whatever its
// other bits, and one that is not finite counts as the largest float of
// its sign. A result is of the same kind. Where a function says what
// number it writes, it writes the float nearest to that number, of two
// that are equally near the one whose last bit is zero. A result that so
// comes out below 2^-126, the smallest float with a whole mantissa, is
// zero; one beyond the largest float is the largest; and a zero has no
// sign.
//
// The sum and the square are the floats nearest to the exact ones. What
// the other functions write is defined by the steps that are given for
// each, and lies as near to the true value as is said there. That is said
// of results between the two limits: one below 2^-126 is zero and one
// beyond the largest float is that float, whatever the true value is.
// The steps take integers of 64 bits at most, which every graphics card
// has, and no sum in them depends on the order in which it is added up.
//
// An array that is written may be the one that is read, and overlaps it in
// no other way. The functions allocate no memory and use less than 32 KiB
// of stack.

enum : size_t {
    // The longest vector that float32_norm() takes.
    FLOAT32_LENGTH_MAX = (size_t)1 << 16,
    // The longest row of scores that float32_softmax() takes.
    FLOAT32_ROW_MAX = (size_t)1 << 24,
    // The floats of a head, which float32_turn() takes two at a time.
    FLOAT32_HEAD = 64,
};

// Writes a[i] + b[i] for each of count floats.
void float32_add(float *sums, const float *a, const float *b, size_t count);

// Writes the square of each of count floats that is above zero, and zero
// for one that is not: what stands between the two matrices of a block.
void float32_square(float *squares, const float *values, size_t count);

// Writes each of `rows` vectors of `length` floats divided by its root
// mean square, and with `scales` not null one over that root for each
// vector. A vector of zeros stays one, with the scale zero. length is from
// 1 to FLOAT32_LENGTH_MAX.
//
// What is written is the true quotient, and the true scale, within 2^-23
// of it. The steps, for a vector:
//
// - The square of each mantissa, a whole number below 2^24, is shifted
//   down by twice what the exponent of its float is below the largest
//   exponent of the vector, and what falls off is dropped. S is the sum of
//   these numbers.
// - Q is the whole part of the quotient of the length, shifted up until
//   it has 63 bits, by the upper 32 bits of S. With n and s the bits that
//   the length and S have, Q * 2^k is the length over S for k = n - s - 31.
// - r is the whole part of the square root of Q * 2^32 where k is even and
//   of Q * 2^31 where it is odd, so that r * 2^h is the square root of the
//   length over S for h = (k - 32) / 2 or (k - 31) / 2.
// - An output is its mantissa times r, with the power of two that makes
//   it the float over the root; the scale is r with its power of two.
void float32_norm(float *normed, float *scales, const float *values, size_t rows,
                  size_t length);

// Turns the pairs of `rows` vectors by angles of the places at which the
// vectors stand, which is how what attention compares knows its place.
// `length` is a multiple of FLOAT32_HEAD, and of each FLOAT32_HEAD floats
// the floats 2i and 2i + 1 are pair i. Row r stands at the place
// first + r % period. Pair i at the place p is turned by p * 10000^(-i/32)
// radians: (a, b) becomes (a cos - b sin, a sin + b cos), and with `back`
// the turn goes the other way.
//
// For a place below 2^32 the cosine and the sine are within 2^-28 of the
// true ones, and at every place a pair keeps its length within 2^-23 of
// it. The steps:
//
// - The angle is counted in turns. T[i] is the part of a turn that
//   10000^(-i/32) radians are, in units of 2^-64. Of p * T[i] the lowest
//   64 bits are kept, and of those the upper 32: u, in units of 2^-32 of a
//   turn.
// - The three highest bits of u say in which eighth of a turn the angle
//   lies, and the 29 below them how far into it: t, in units of 2^-29 of
//   the eighth. In every second eighth 1 - t takes the place of t.
// - The sine and the cosine of t eighths are the first six terms of
//   their series in t, with the numbers of the terms in units of 2^-32,
//   added up from the last term on, every product cut off below 2^-32.
//   By the eighth they are the cosine and the sine of the angle, in the
//   one order or the other, each with its sign.
// - Of the two products that an output is made of, each a mantissa times a
//   cosine or a sine, the one of the float with the smaller exponent is
//   shifted down to the exponent of the other, what falls off is dropped,
//   and their sum or difference is the output.
void float32_turn(float *turned, const float *values, size_t rows, size_t length,
                  uint64_t first, size_t period, bool back);

// Writes for each of `rows` rows of `length` scores their shares: e to the
// power of a score over the sum of these powers of the row, as attention
// weighs what it reads and as the model says how likely a token is. The
// scores are taken times 2^power, which is from -64 to 64, and length is
// from 1 to FLOAT32_ROW_MAX. With `causal` row r has its first
// r % length + 1 scores, and the shares of the others are zero: a place
// reads from itself and from the places before it.
//
// The shares of a row come to one within 2^-23, and where no score is
// further from zero than 2^36 they stand to each other as the true ones
// do, within 2^-22 of the largest. The steps, for a row:
//
// - A score times 2^power is cut off toward zero to a multiple of 2^-26,
//   and is no further from zero than 2^36. d is what it then lies below
//   the largest of the row.
// - e^-d is 2^-(d * log2 e). The product is taken with log2 e in units of
//   2^-31, so it counts in units of 2^-57: n is its whole part, the eight
//   bits below that are i, and the 32 bits below those are w', in units
//   of 2^-40. w is w' times ln 2, cut off to units of 2^-32. The power is
//   P[i] * (1 - w + w^2 / 2) / 2^n, where P[i] is 2^-(i/256) in units of
//   2^-31; w^2 / 2, the product with P[i] and the division by 2^n each
//   drop what is below 2^-32. It is within 2^-28 of the true power, and
//   no larger for a larger d. A score that is 64 or more below the
//   largest has the power zero.
// - R is the whole part of 2^62 over the upper 32 bits of the sum of the
//   powers. A share is its power times R, with the power of two that
//   makes R one over the sum.
void float32_softmax(float *shares, const float *scores, size_t rows, size_t length, int power,
                     bool causal);

// The way back. Training brings back to every result of the way forward
// its gradient, how much the loss of the model changes with it, and the
// three functions below write the gradients of what a result was computed
// from. A sum passes its gradients on to both of its floats as they are,
// and those of a turn are turned the other way, with `back`.

// The way back of float32_square(): writes for each of count floats twice
// what of values[i] is above zero, times gradients[i].
void float32_square_back(float *back, const float *values, const float *gradients, size_t count);

// The way back of float32_norm(). `normed` and `scales` are what that
// function wrote for `rows` vectors of `length` floats, and `gradients`
// are those of the normed floats. With y the normed floats of a vector, s
// its scale and g its gradients, what is written for the vector is
//
//     s * (g[i] - y[i] * c),   where c is the mean of the y[j] * g[j].
//
// The steps, for a vector:
//
// - Of the products y[j] * g[j] that are not zero, E is the largest
//   exponent, as the sum of the exponents of the two floats. The product
//   of two mantissas, a whole number below 2^48, is shifted down by ten
//   bits and by what the exponent of the product is below E, and what
//   falls off is dropped. S is the sum of these numbers, each with the
//   sign of its product: the sum of the products, within length * 2^-36
//   of the largest of them.
// - c is the float nearest to S over the length.
// - y[i] * c, then g[i] less that, then s times the difference: each of
//   the three is the float nearest to the exact number.
void float32_norm_back(float *back, const float *normed, const float *scales,
                       const float *gradients, size_t rows, size_t length);

// The way back of float32_softmax(). `shares` are what that function
// wrote with the same `length`, `power` and `causal`, and `gradients` are
// those of the shares. With p the shares of a row and g its gradients,
// what is written for a score that the row has is
//
//     p[i] * (g[i] - c) * 2^power,   where c is the sum of the p[j] * g[j],
//
// and zero for the others. The steps, for a row:
//
// - S is the sum of the products p[j] * g[j] of the scores that the row
//   has, taken as in float32_norm_back(), and c is the float nearest to
//   it.
// - g[i] less c is the float nearest to the difference, and what is
//   written is the float nearest to p[i] times that float times 2^power.
void float32_softmax_back(float *back, const float *shares, const float *gradients, size_t rows,
                          size_t length, int power, bool causal);

// The step. Training changes a weight by its gradients from step to step,
// here by the rule that is known as Adam: the weight goes against a mean
// of its gradients, as far as that mean is of the root of a mean of their
// squares, so that the size of the gradients does not set the size of the
// step. `first` and `second` hold the two means of every weight from one
// step to the next, and are zero before the first step.
//
// Writes for each of count weights, with g its gradient:
//
//     first  = first + first_part * (g - first)
//     second = second + second_part * (g * g - second)
//     weight = weight - rate * (first / (root(second) + floor))
//
// one line after another, the third with what the first two have written.
// Each operation is the float nearest to the exact number, in the order in
// which a line is read from its innermost brackets out. The root is the
// square root, and that of a number that is not above zero is zero.
// `floor` is above zero. What the means of the first steps lack, a caller
// makes up in `rate` and in `floor`.
void float32_adam(float *weights, float *first, float *second, const float *gradients,
                  size_t count, float rate, float first_part, float second_part, float floor);

#endif
