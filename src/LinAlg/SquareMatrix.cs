using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace LinAlg;

/// <summary>
/// Represents a square matrix of elements of type <typeparamref name="T"/>.
/// </summary>
/// <typeparam name="T">The numeric element type.</typeparam>
public sealed class SquareMatrix<T> : IMatrix<T>
    where T : INumberBase<T>
{
    private readonly int _size;
    private readonly T[] _values;

    /// <summary>
    /// Gets the number of rows and columns in the matrix.
    /// </summary>
    public int Size => _size;

    /// <summary>
    /// Gets the number of rows in the matrix.
    /// </summary>
    public int RowCount => _size;

    /// <summary>
    /// Gets the number of columns in the matrix.
    /// </summary>
    public int ColumnCount => _size;

    /// <summary>
    /// Gets the total number of elements in the matrix.
    /// </summary>
    public long FlattenedLength => (long)_size * _size;

    /// <summary>
    /// Gets a value indicating whether the matrix is square, which is always <see langword="true"/>.
    /// </summary>
    public bool IsSquare => true;

    /// <summary>
    /// Initializes a new square matrix with the specified size.
    /// </summary>
    /// <param name="size">The number of rows and columns.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="size"/> is negative.</exception>
    /// <exception cref="OverflowException">The total number of elements exceeds the maximum array length.</exception>
    public SquareMatrix(int size)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(size);

        int length = checked(size * size);

        _size = size;
        _values = new T[length];
    }

    private SquareMatrix(int size, T[] values)
    {
        _size = size;
        _values = values;
    }

    /// <summary>
    /// Gets or sets the element at the specified row and column.
    /// </summary>
    /// <remarks>Does bounds checking. Use <see cref="UncheckedGet"/> and <see cref="UncheckedSet"/>
    /// for unchecked access.</remarks>
    /// <param name="row">The zero-based row index.</param>
    /// <param name="column">The zero-based column index.</param>
    /// <returns>The element at the specified row and column.</returns>
    /// <exception cref="IndexOutOfRangeException">The row or column index is outside the matrix bounds.</exception>
    public T this[int row, int column]
    {
        get
        {
            if ((uint)row >= (uint)_size ||
                (uint)column >= (uint)_size)
                throw new IndexOutOfRangeException("Row or column value out of bounds");

            return UncheckedGet(row, column);
        }

        set
        {
            if ((uint)row >= (uint)_size ||
                (uint)column >= (uint)_size)
                throw new IndexOutOfRangeException("Row or column value out of bounds");

            UncheckedSet(row, column, value);
        }
    }

    /// <summary>
    /// Gets or sets the specified row.
    /// </summary>
    /// <remarks>
    /// The getter returns a writable view over the row without copying.
    /// The setter replaces the entire row and requires a span whose length equals the size of the matrix.
    /// </remarks>
    /// <param name="row">The zero-based row index.</param>
    /// <returns>A span over the elements of the specified row.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="row"/> is outside the valid range.</exception>
    /// <exception cref="ArgumentException">The assigned span's length does not equal the size of the matrix.</exception>
    public Span<T> this[int row]
    {
        get
        {
            if ((uint)row >= (uint)_size)
                throw new IndexOutOfRangeException("Row value out of bounds");

            return new Span<T>(_values, row * _size, _size);
        }

        set
        {
            if ((uint)row >= (uint)_size)
                throw new IndexOutOfRangeException("Row value out of bounds");

            if (value.Length != _size)
                throw new ArgumentException(
                    $"Row span must have length of {_size}.", nameof(value));

            var rowSpan = new Span<T>(_values, row * _size, _size);

            value.CopyTo(rowSpan);
        }
    }

    /// <summary>
    /// Gets or sets the specified row, supporting from-end indexing.
    /// </summary>
    /// <remarks>
    /// The getter returns a writable view over the row without copying.
    /// The setter replaces the entire row and requires a span whose length equals the size of the matrix.
    /// </remarks>
    /// <param name="row">The zero-based row index, or a from-end index.</param>
    /// <returns>A span over the elements of the specified row.</returns>
    /// <exception cref="IndexOutOfRangeException">The resolved row index is outside the matrix bounds.</exception>
    /// <exception cref="ArgumentException">The assigned span's length does not equal the size of the matrix.</exception>
    public Span<T> this[Index row]
    {
        get => this[row.IsFromEnd ? _size - row.Value : row.Value];

        set => this[row.IsFromEnd ? _size - row.Value : row.Value] = value;
    }

    /// <summary>
    /// Gets the element at the specified row and column.
    /// </summary>
    /// <remarks>No bounds checking is performed.</remarks>
    /// <param name="row">The zero-based row index.</param>
    /// <param name="column">The zero-based column index.</param>
    /// <returns>The element at the specified row and column.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public T UncheckedGet(int row, int column)
    {
        return _values[row * _size + column];
    }

    /// <summary>
    /// Sets the element at the specified row and column.
    /// </summary>
    /// <remarks>No bounds checking is performed.</remarks>
    /// <param name="row">The zero-based row index.</param>
    /// <param name="column">The zero-based column index.</param>
    /// <param name="value">The value to assign.</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void UncheckedSet(int row, int column, T value)
    {
        _values[row * _size + column] = value;
    }

    /// <summary>
    /// Exposes the underlying values as a span.
    /// </summary>
    /// <returns>A span that represents the underlying values.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> AsSpan()
    {
        return new(_values);
    }

    /// <summary>
    /// Returns the transpose of the matrix.
    /// </summary>
    /// <returns>A new matrix with rows and columns swapped.</returns>
    public SquareMatrix<T> Transpose()
    {
        if (_size is 0)
            return new SquareMatrix<T>(0);

        var result = new SquareMatrix<T>(_size);

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < _size; column++)
            {
                result.UncheckedSet(column, row, UncheckedGet(row, column));
            }
        }

        return result;
    }

    /// <summary>
    /// Transposes this matrix in place by swapping elements across the main diagonal.
    /// </summary>
    public void TransposeInPlace()
    {
        for (int row = 0; row < _size; row++)
        {
            for (int column = row + 1; column < _size; column++)
            {
                T temp = UncheckedGet(row, column);
                UncheckedSet(row, column, UncheckedGet(column, row));
                UncheckedSet(column, row, temp);
            }
        }
    }

    /// <summary>
    /// Multiplies this matrix by another square matrix.
    /// </summary>
    /// <param name="other">The matrix to multiply by.</param>
    /// <returns>A new matrix containing the matrix product.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The size of <paramref name="other"/> does not match this matrix.</exception>
    public SquareMatrix<T> Multiply(SquareMatrix<T> other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (_size != other._size)
        {
            throw new ArgumentException(
                $"Cannot multiply a {_size}x{_size} matrix by a {other._size}x{other._size} matrix. Dimensions must match.",
                nameof(other));
        }

        if (_size is 0)
            return new SquareMatrix<T>(0);

        T[] result = MatrixMultiplier.Multiply(_values, other._values, _size, _size, _size);
        return new SquareMatrix<T>(_size, result);
    }

    /// <summary>
    /// Multiplies every element of this matrix by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply each element by.</param>
    /// <returns>A new matrix containing the scaled elements.</returns>
    public SquareMatrix<T> Multiply(T scalar)
    {
        if (_size is 0)
            return new SquareMatrix<T>(0);

        T[] result = MatrixScalarMultiplier.Multiply(_values, scalar);
        return new SquareMatrix<T>(_size, result);
    }

    /// <summary>
    /// Determines whether the matrix is diagonal.
    /// </summary>
    /// <returns><see langword="true"/> if all elements outside the main diagonal are zero;
    /// otherwise, <see langword="false"/>.</returns>
    public bool IsDiagonal()
    {
        if (_size <= 1)
            return true;

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < _size; column++)
            {
                if (row != column && !T.IsZero(UncheckedGet(row, column)))
                    return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Determines whether this matrix is an identity matrix.
    /// </summary>
    /// <returns><see langword="true"/> if the matrix contains ones on the diagonal and zeros elsewhere;
    /// otherwise, <see langword="false"/>.</returns>
    public bool IsIdentity()
    {
        if (_size is 1)
            return UncheckedGet(0, 0) == T.One;

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < _size; column++)
            {
                T value = UncheckedGet(row, column);

                if (row == column)
                {
                    if (value != T.One)
                        return false;
                }
                else if (!T.IsZero(value))
                {
                    return false;
                }
            }
        }

        return true;
    }

    /// <summary>
    /// Determines whether the matrix is symmetric.
    /// </summary>
    /// <returns><see langword="true"/> if the matrix is equal to its transpose; otherwise,
    /// <see langword="false"/>.</returns>
    public bool IsSymmetric()
    {
        for (int row = 0; row < _size; row++)
        {
            for (int column = row + 1; column < _size; column++)
            {
                if (UncheckedGet(row, column) != UncheckedGet(column, row))
                    return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Determines whether all entries below the main diagonal are zero.
    /// </summary>
    /// <returns><see langword="true"/> if the matrix is upper triangular; otherwise,
    /// <see langword="false"/>.</returns>
    public bool IsUpperTriangular()
    {
        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < row; column++)
            {
                if (!T.IsZero(UncheckedGet(row, column)))
                    return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Determines whether all entries above the main diagonal are zero.
    /// </summary>
    /// <returns><see langword="true"/> if the matrix is lower triangular; otherwise,
    /// <see langword="false"/>.</returns>
    public bool IsLowerTriangular()
    {
        for (int row = 0; row < _size; row++)
        {
            for (int column = row + 1; column < _size; column++)
            {
                if (!T.IsZero(UncheckedGet(row, column)))
                    return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Determines whether all elements of the matrix are zero.
    /// </summary>
    /// <returns><see langword="true"/> if all elements are zero; otherwise, <see langword="false"/>.</returns>
    public bool IsZero()
    {
        for (int i = 0; i < _values.Length; i++)
        {
            if (!T.IsZero(_values[i]))
                return false;
        }

        return true;
    }

    /// <summary>
    /// Determines whether the matrix is a scalar matrix.
    /// </summary>
    /// <returns><see langword="true"/> if the matrix is a diagonal matrix whose diagonal elements are all equal;
    /// otherwise, <see langword="false"/>.</returns>
    public bool IsScalar()
    {
        if (_size is 0)
            return true;

        T diagonal = UncheckedGet(0, 0);

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < _size; column++)
            {
                T value = UncheckedGet(row, column);

                if (row == column)
                {
                    if (value != diagonal)
                        return false;
                }
                else if (!T.IsZero(value))
                {
                    return false;
                }
            }
        }

        return true;
    }

    /// <summary>
    /// Determines whether the matrix is equal to the negation of its transpose.
    /// </summary>
    public bool IsSkewSymmetric()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Determines whether the matrix has a multiplicative inverse.
    /// </summary>
    public bool IsInvertible()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Determines whether the determinant of the matrix is zero.
    /// </summary>
    /// <returns><see langword="true"/> if the determinant is zero; otherwise, <see langword="false"/>.</returns>
    public bool IsSingular()
    {
        return Determinant() == T.Zero;
    }

    /// <summary>
    /// Determines whether the matrix satisfies AᵀA = AAᵀ = I.
    /// </summary>
    public bool IsOrthogonal()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Determines whether the matrix satisfies A² = A.
    /// </summary>
    public bool IsIdempotent()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Determines whether there exists a positive integer k such that Aᵏ = 0.
    /// </summary>
    public bool IsNilpotent()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Determines whether the matrix satisfies A² = I.
    /// </summary>
    public bool IsInvolutory()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Gets the sum of the elements on the main diagonal.
    /// </summary>
    /// <returns>The sum of the elements on the main diagonal.</returns>
    public T Trace()
    {
        T accumulator = T.Zero;

        for (int i = 0; i < _size; i++)
        {
            accumulator += UncheckedGet(i, i);
        }

        return accumulator;
    }

    /// <summary>
    /// Gets the determinant of the matrix.
    /// </summary>
    /// <returns>The determinant of the matrix.</returns>
    /// <exception cref="NotImplementedException">The determinant is not implemented for matrices larger than 3x3.</exception>
    public T Determinant()
    {
        return _size switch
        {
            0 => T.One,
            1 => UncheckedGet(0, 0),
            2 => Determinant2x2(),
            3 => Determinant3x3(),
            _ => throw new NotImplementedException($"Determinant is not implemented for {_size}x{_size} matrices.")
        };
    }

    /// <summary>
    /// Gets the dimension of the vector space generated by the rows or columns of the matrix.
    /// </summary>
    public int Rank()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Gets the dimension of the kernel (null space) of the matrix.
    /// </summary>
    public int Nullity()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Returns the multiplicative inverse of this matrix.
    /// </summary>
    public SquareMatrix<T> Inverse()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Returns the submatrix obtained by deleting the specified row and column.
    /// </summary>
    public SquareMatrix<T> Minor(int row, int column)
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Returns the cofactor of the element at the specified row and column.
    /// </summary>
    public T Cofactor(int row, int column)
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Returns the adjugate (classical adjoint) of this matrix.
    /// </summary>
    public SquareMatrix<T> Adjugate()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Adds another square matrix to this matrix element-wise.
    /// </summary>
    /// <param name="other">The matrix to add.</param>
    /// <returns>A new matrix containing the element-wise sum.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The size of <paramref name="other"/> does not match this matrix.</exception>
    public SquareMatrix<T> Add(SquareMatrix<T> other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (_size != other._size)
        {
            throw new ArgumentException(
                $"Cannot add a {other._size}x{other._size} matrix to a {_size}x{_size} matrix. Dimensions must match.",
                nameof(other));
        }

        return AddValues(other);
    }

    /// <summary>
    /// Subtracts another square matrix from this matrix element-wise.
    /// </summary>
    /// <param name="other">The matrix to subtract.</param>
    /// <returns>A new matrix containing the element-wise difference.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The size of <paramref name="other"/> does not match this matrix.</exception>
    public SquareMatrix<T> Subtract(SquareMatrix<T> other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (_size != other._size)
        {
            throw new ArgumentException(
                $"Cannot subtract a {other._size}x{other._size} matrix from a {_size}x{_size} matrix. Dimensions must match.",
                nameof(other));
        }

        return SubtractValues(other);
    }

    /// <summary>
    /// Adds two square matrices element-wise.
    /// </summary>
    /// <param name="left">The first matrix.</param>
    /// <param name="right">The second matrix.</param>
    /// <returns>A new matrix containing the element-wise sum.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The sizes of <paramref name="left"/> and <paramref name="right"/> do not match.</exception>
    public static SquareMatrix<T> operator +(SquareMatrix<T> left, SquareMatrix<T> right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        return left.Add(right);
    }

    /// <summary>
    /// Subtracts one square matrix from another element-wise.
    /// </summary>
    /// <param name="left">The matrix to subtract from.</param>
    /// <param name="right">The matrix to subtract.</param>
    /// <returns>A new matrix containing the element-wise difference.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The sizes of <paramref name="left"/> and <paramref name="right"/> do not match.</exception>
    public static SquareMatrix<T> operator -(SquareMatrix<T> left, SquareMatrix<T> right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        return left.Subtract(right);
    }

    /// <summary>
    /// Multiplies two square matrices.
    /// </summary>
    /// <param name="left">The left matrix.</param>
    /// <param name="right">The right matrix.</param>
    /// <returns>A new matrix containing the matrix product.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The sizes of <paramref name="left"/> and <paramref name="right"/> do not match.</exception>
    public static SquareMatrix<T> operator *(SquareMatrix<T> left, SquareMatrix<T> right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        return left.Multiply(right);
    }

    /// <summary>
    /// Multiplies every element of a matrix by a scalar value.
    /// </summary>
    /// <param name="matrix">The matrix to scale.</param>
    /// <param name="scalar">The scalar value to multiply each element by.</param>
    /// <returns>A new matrix containing the scaled elements.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="matrix"/> is <see langword="null"/>.</exception>
    public static SquareMatrix<T> operator *(SquareMatrix<T> matrix, T scalar)
    {
        ArgumentNullException.ThrowIfNull(matrix);

        return matrix.Multiply(scalar);
    }

    /// <summary>
    /// Multiplies every element of a matrix by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply each element by.</param>
    /// <param name="matrix">The matrix to scale.</param>
    /// <returns>A new matrix containing the scaled elements.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="matrix"/> is <see langword="null"/>.</exception>
    public static SquareMatrix<T> operator *(T scalar, SquareMatrix<T> matrix)
    {
        ArgumentNullException.ThrowIfNull(matrix);

        return matrix.Multiply(scalar);
    }

    IMatrix<T> IMatrix<T>.Transpose()
    {
        return Transpose();
    }

    IMatrix<T> IMatrix<T>.Inverse()
    {
        return Inverse();
    }

    IMatrix<T> IMatrix<T>.Minor(int row, int column)
    {
        return Minor(row, column);
    }

    IMatrix<T> IMatrix<T>.Adjugate()
    {
        return Adjugate();
    }

    IMatrix<T> IMatrix<T>.Add(IMatrix<T> other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (_size != other.RowCount || _size != other.ColumnCount)
        {
            throw new ArgumentException(
                $"Cannot add a {other.RowCount}x{other.ColumnCount} matrix to a {_size}x{_size} matrix. Dimensions must match.",
                nameof(other));
        }

        if (other is SquareMatrix<T> square)
            return AddValues(square);

        var result = new SquareMatrix<T>(_size);

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < _size; column++)
            {
                result.UncheckedSet(row, column, UncheckedGet(row, column) + other[row, column]);
            }
        }

        return result;
    }

    IMatrix<T> IMatrix<T>.Subtract(IMatrix<T> other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (_size != other.RowCount || _size != other.ColumnCount)
        {
            throw new ArgumentException(
                $"Cannot subtract a {other.RowCount}x{other.ColumnCount} matrix from a {_size}x{_size} matrix. Dimensions must match.",
                nameof(other));
        }

        if (other is SquareMatrix<T> square)
            return SubtractValues(square);

        var result = new SquareMatrix<T>(_size);

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < _size; column++)
            {
                result.UncheckedSet(row, column, UncheckedGet(row, column) - other[row, column]);
            }
        }

        return result;
    }

    IMatrix<T> IMatrix<T>.Multiply(IMatrix<T> other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (_size != other.RowCount)
        {
            throw new ArgumentException(
                $"Cannot multiply a {_size}x{_size} matrix by a {other.RowCount}x{other.ColumnCount} matrix. Column count of the left matrix must match row count of the right matrix.",
                nameof(other));
        }

        if (other is SquareMatrix<T> square)
            return Multiply(square);

        int columns = other.ColumnCount;

        if (_size is 0 || columns is 0)
        {
            return _size == columns
                ? new SquareMatrix<T>(_size)
                : new RowMajorMatrix<T>(_size, columns);
        }

        var right = new T[checked(_size * columns)];

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < columns; column++)
            {
                right[row * columns + column] = other[row, column];
            }
        }

        T[] values = MatrixMultiplier.Multiply(_values, right, _size, _size, columns);

        if (_size == columns)
            return new SquareMatrix<T>(_size, values);

        var result = new RowMajorMatrix<T>(_size, columns);

        for (int row = 0; row < _size; row++)
        {
            for (int column = 0; column < columns; column++)
            {
                result[row, column] = values[row * columns + column];
            }
        }

        return result;
    }

    IMatrix<T> IMatrix<T>.Multiply(T scalar)
    {
        return Multiply(scalar);
    }

    private SquareMatrix<T> AddValues(SquareMatrix<T> other)
    {
        if (_size is 0)
            return new SquareMatrix<T>(0);

        var result = new SquareMatrix<T>(_size);

        for (int i = 0; i < _values.Length; i++)
        {
            result._values[i] = _values[i] + other._values[i];
        }

        return result;
    }

    private SquareMatrix<T> SubtractValues(SquareMatrix<T> other)
    {
        if (_size is 0)
            return new SquareMatrix<T>(0);

        var result = new SquareMatrix<T>(_size);

        for (int i = 0; i < _values.Length; i++)
        {
            result._values[i] = _values[i] - other._values[i];
        }

        return result;
    }

    /// <summary>
    /// Calculates the determinant of the 2 x 2 matrix.
    /// </summary>
    /// <remarks>
    /// Call only after ensuring the matrix is 2-by-2.
    /// </remarks>
    /// <returns>The determinant of the 2 x 2 matrix.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private T Determinant2x2()
    {
        return UncheckedGet(0, 0) * UncheckedGet(1, 1) - UncheckedGet(0, 1) * UncheckedGet(1, 0);
    }

    /// <summary>
    /// Calculates the determinant of the 3-by-3 matrix.
    /// </summary>
    /// <remarks>
    /// Call only after ensuring the matrix is 3-by-3.
    /// </remarks>
    /// <returns>The determinant of the matrix.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private T Determinant3x3()
    {
        T a = UncheckedGet(0, 0);
        T b = UncheckedGet(0, 1);
        T c = UncheckedGet(0, 2);
        T d = UncheckedGet(1, 0);
        T e = UncheckedGet(1, 1);
        T f = UncheckedGet(1, 2);
        T g = UncheckedGet(2, 0);
        T h = UncheckedGet(2, 1);
        T i = UncheckedGet(2, 2);

        return a * (e * i - f * h)
             - b * (d * i - f * g)
             + c * (d * h - e * g);
    }
}
