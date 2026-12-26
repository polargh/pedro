/*
 * Copyright (c) 2026 Pedro Pathing
 * SPDX-License-Identifier: BSD-3-Clause
 */
package com.pedropathing.math;

import java.util.Arrays;

/**
 * A generic n-dimensional vector class.
 */
public class Vector {
    public final double[] elements;

    private Vector(double[] elements, boolean noCopy) {
        this.elements = elements;
    }

    static Vector wrap(double[] elements) {
        return new Vector(elements, true);
    }

    /**
     * Constructs a vector from an existing array.
     *
     * @param elements The values to store.
     */
    public Vector(double... elements) {
        this.elements = Arrays.copyOf(elements, elements.length);
    }

    /**
     * @return The dimensionality (length) of the vector.
     */
    public int size() {
        return elements.length;
    }

    /**
     * Gets a value at a specific index.
     *
     * @param i 0-based index.
     */
    public double get(int i) {
        return elements[i];
    }

    /**
     * Calculates the Euclidean norm (magnitude).
     */
    public double magnitude() {
        return Math.sqrt(magnitudeSquared());
    }

    public double magnitudeSquared() {
        double sum = 0.0;
        double[] e = this.elements;
        for (int i = 0; i < e.length; i++) {
            sum += e[i] * e[i];
        }
        return sum;
    }

    public Vector normalized() {
        double magnitude = magnitude();
        if (magnitude < 1e-6) throw new IllegalArgumentException("Cannot normalize 0 vector");
        return div(magnitude);
    }

    /**
     * Multiplies this vector by a scalar.
     */
    public Vector times(double scalar) {
        double[] e = this.elements;
        double[] result = new double[e.length];
        for (int i = 0; i < e.length; i++) {
            result[i] = e[i] * scalar;
        }
        return wrap(result);
    }

    /**
     * Multiplies this vector by a scalar.
     */
    public Vector div(double scalar) {
        if (scalar == 0) throw new ArithmeticException("Cannot divide Vector by 0");
        double inv = 1.0 / scalar;
        double[] e = this.elements;
        double[] result = new double[e.length];
        for (int i = 0; i < e.length; i++) {
            result[i] = e[i] * inv;
        }
        return wrap(result);
    }

    /**
     * Adds another vector to this one.
     */
    public Vector plus(Vector other) {
        if (this.elements.length != other.elements.length) {
            throw new IllegalArgumentException("Vector sizes must match.");
        }
        int n = elements.length;
        double[] result = new double[n];
        for (int i = 0; i < n; i++) {
            result[i] = this.elements[i] + other.elements[i];
        }
        return wrap(result);
    }

    /**
     * Adds another vector to this one.
     */
    public Vector minus(Vector other) {
        if (this.elements.length != other.elements.length) {
            throw new IllegalArgumentException("Vector sizes must match.");
        }
        int n = elements.length;
        double[] result = new double[n];
        for (int i = 0; i < n; i++) {
            result[i] = this.elements[i] - other.elements[i];
        }
        return wrap(result);
    }

    /**
     * Computes the dot product of two vectors.
     */
    public double dot(Vector other) {
        if (this.elements.length != other.elements.length) {
            throw new IllegalArgumentException("Vector sizes must match.");
        }
        double sum = 0.0;
        double[] a = this.elements;
        double[] b = other.elements;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    public Vector hadamard(Vector other) {
        if (this.elements.length != other.elements.length) {
            throw new IllegalArgumentException("Vector sizes must match.");
        }
        int n = elements.length;
        double[] result = new double[n];
        for (int i = 0; i < n; i++) {
            result[i] = this.elements[i] * other.elements[i];
        }
        return wrap(result);
    }

    /**
     * Transforms this vector by a matrix (Matrix * Vector).
     * In linear algebra, this is the standard way to apply rotations, scales, or shears.
     * * @param m The transformation matrix.
     *
     * @return A new Vector resulting from the transformation.
     * @throws IllegalArgumentException if the matrix columns do not match vector size.
     */
    public Vector transform(Matrix m) {
        if (m.cols != this.elements.length) {
            throw new IllegalArgumentException("Matrix columns must match vector size for transformation.");
        }

        double[] result = new double[m.rows];
        double[] md = m.data;
        double[] e = this.elements;
        int cols = m.cols;
        for (int i = 0; i < m.rows; i++) {
            int rowOff = i * cols;
            double sum = 0.0;
            for (int j = 0; j < cols; j++) {
                sum += md[rowOff + j] * e[j];
            }
            result[i] = sum;
        }
        return wrap(result);
    }

    public Vector2D toVector2D() {
        if (elements.length != 2) throw new IllegalArgumentException("Vector must have exactly 2 elements.");
        return Vector2D.cartesian(elements[0], elements[1]);
    }

    public Vector abs() {
        int n = elements.length;
        double[] result = new double[n];
        for (int i = 0; i < n; i++) {
            result[i] = Math.abs(elements[i]);
        }
        return wrap(result);
    }

    /**
     * Creates a unit vector of the specified dimensionality with a value of 1 at the specified index.
     *
     * @param i   The index at which the value is set to 1 (0-based indexing).
     * @param dim The total number of dimensions in the vector.
     * @return A unit vector with 1 at the specified index and 0 elsewhere.
     * @throws ArrayIndexOutOfBoundsException if the specified index {@code i} is out of bounds.
     */
    public static Vector e(int i, int dim) {
        double[] data = new double[dim];
        data[i] = 1.0;
        return wrap(data);
    }

    public static Vector zero(int dim) {
        return wrap(new double[dim]);
    }

    public Vector projectOnto(Vector other) {
        return other.times(dot(other) / other.magnitudeSquared());
    }

    public double quadraticForm(Matrix m) {
        if (m.cols != this.elements.length || m.rows != this.elements.length) {
            throw new IllegalArgumentException("Matrix dimensions must match vector size.");
        }
        double total = 0.0;
        double[] md = m.data;
        double[] e = this.elements;
        int n = e.length;
        for (int i = 0; i < n; i++) {
            int rowOff = i * n;
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += md[rowOff + j] * e[j];
            }
            total += e[i] * sum;
        }
        return total;
    }

    public double angleTo(Vector other) {
        if (this.isZero() || other.isZero()) {
            throw new IllegalArgumentException("Cannot calculate angle to or from a zero vector.");
        }
        double cosTheta = dot(other) / (magnitude() * other.magnitude());
        cosTheta = Math.max(-1.0, Math.min(1.0, cosTheta));
        return Math.acos(cosTheta);
    }

    public double distance(Vector other) {
        if (this.elements.length != other.elements.length) {
            throw new IllegalArgumentException("Vector sizes must match.");
        }
        double sum = 0.0;
        double[] a = this.elements;
        double[] b = other.elements;
        for (int i = 0; i < a.length; i++) {
            double d = a[i] - b[i];
            sum += d * d;
        }
        return Math.sqrt(sum);
    }

    public Matrix toMatrix() {
        return Matrix.wrap(elements.clone(), elements.length, 1);
    }

    public double[] elements() {
        return elements.clone();
    }

    public boolean isZero() {
        return magnitudeSquared() < 1e-9;
    }

    public Matrix outer(Vector other) {
        int m = elements.length;
        int n = other.elements.length;
        double[] result = new double[m * n];
        for (int i = 0; i < m; i++) {
            double ai = elements[i];
            int rowOff = i * n;
            for (int j = 0; j < n; j++) {
                result[rowOff + j] = ai * other.elements[j];
            }
        }
        return Matrix.wrap(result, m, n);
    }

    public Vector cross(Vector other) {
        if (elements.length != 3 || other.elements.length != 3)
            throw new UnsupportedOperationException("Cross product only implemented in 3D");
        return wrap(new double[] {
            elements[1] * other.elements[2] - elements[2] * other.elements[1],
            elements[2] * other.elements[0] - elements[0] * other.elements[2],
            elements[0] * other.elements[1] - elements[1] * other.elements[0]
        });
    }

    public static Vector[] gramSchmidt(Vector... vectors) {
        int k = vectors.length;
        Vector[] result = new Vector[k];
        if (k == 0) return result;
        int dim = vectors[0].elements.length;
        double[][] basis = new double[k][];

        for (int i = 0; i < k; i++) {
            basis[i] = vectors[i].elements.clone();
        }

        for (int i = 0; i < k; i++) {
            double[] bi = basis[i];
            double normSq = 0.0;
            for (int d = 0; d < dim; d++) normSq += bi[d] * bi[d];
            double norm = Math.sqrt(normSq);
            if (norm < 1e-10) {
                throw new ArithmeticException(
                        "Vectors are linearly dependent (zero vector encountered during Gram-Schmidt).");
            }
            double invNorm = 1.0 / norm;
            for (int d = 0; d < dim; d++) bi[d] *= invNorm;

            for (int j = i + 1; j < k; j++) {
                double[] bj = basis[j];
                double comp = 0.0;
                for (int d = 0; d < dim; d++) comp += bi[d] * bj[d];
                for (int d = 0; d < dim; d++) bj[d] -= bi[d] * comp;
            }
            result[i] = wrap(bi);
        }

        return result;
    }

    @Override
    public String toString() {
        return "Vector{" + "elements=" + Arrays.toString(elements) + '}';
    }
}
