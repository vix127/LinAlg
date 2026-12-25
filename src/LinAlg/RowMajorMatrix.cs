using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LinAlg;

public class RowMajorMatrix<T> : IMatrix<T>
    where T : INumberBase<T>
{
    private readonly int _rows;
    private readonly int _columns;
    private readonly T[] _values;

    /// <summary>
    /// Gets the number of rows in the matrix.
    /// </summary>
    public int RowCount => _rows;

    /// <summary>
    /// Gets the number of columns in the matrix.
    /// </summary>
    public int ColumnCount => _columns;

    /// <summary>
    /// Gets the total number of elements in the matrix.
    /// </summary>
    public long FlattenedLength => (long)_rows * _columns;

    /// <summary>
    /// Gets a value indicating whether the matrix has the same number of rows and columns.
    /// </summary>
    public bool IsSquare => _rows == _columns;

    /// <summary>
    /// Initializes a new matrix with the specified number of rows and columns.
    /// </summary>
    /// <remarks>Throws an exception if the number of rows or columns is negative, or if the total number of
    /// elements exceeds the maximum array length.</remarks>
    /// <param name="rows">The number of rows.</param>
    /// <param name="columns">The number of columns.</param>
    public RowMajorMatrix(int rows, int columns)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);

        int length = checked(rows * columns);

        _rows = rows;
        _columns = columns;

        _values = new T[length];
    }

    private RowMajorMatrix(int rows, int columns, T[] values)
    {
        _rows = rows;
        _columns = columns;
        _values = values;
    }

    /// <summary>
    /// Gets or sets the element at the specified row and column.
    /// </summary>
    /// <remarks>Does bounds checking. Use UncheckedGet and UncheckedSet methods for unchecked access.</remarks>
    /// <param name="row">The zero-based row index.</param>
    /// <param name="column">The zero-based column index.</param>
    /// <returns>The element at the specified row and column.</returns>
    /// <exception cref="IndexOutOfRangeException">The row or column index is outside the matrix bounds.</exception>
    public T this[int row, int column]
    {
        get
        {
            if ((uint)row >= (uint)_rows ||
                (uint)column >= (uint)_columns)
                throw new IndexOutOfRangeException("Row or column value out of bounds");

            return UncheckedGet(row, column);
        }

        set
        {
            if ((uint)row >= (uint)_rows ||
                (uint)column >= (uint)_columns)
                throw new IndexOutOfRangeException("Row or column value out of bounds");

            UncheckedSet(row, column, value);
        }
    }

    /// <summary>
    /// Gets or sets the specified row.
    /// </summary>
    /// <remarks>
    /// The getter returns a writable view over the row without copying.
    /// The setter replaces the entire row and requires a span whose length equals the column count.
    /// </remarks>
    /// <param name="row">The zero-based row index.</param>
    /// <returns>A span over the elements of the specified row.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="row"/> is outside the valid range.</exception>
    /// <exception cref="ArgumentException">The assigned span's length does not equal the column count.</exception>
    public Span<T> this[int row]
    {
        get
        {
            if ((uint)row >= (uint)_rows)
                throw new IndexOutOfRangeException("Row value out of bounds");

            return new Span<T>(_values, row * _columns, _columns);
        }

        set
        {
            if ((uint)row >= (uint)_rows)
                throw new IndexOutOfRangeException("Row value out of bounds");

            if (value.Length != _columns)
                throw new ArgumentException(
                    $"Row span must have length of {_columns}.", nameof(value));

            var rowSpan = new Span<T>(_values, row * _columns, _columns);

            value.CopyTo(rowSpan);
        }
    }

    /// <summary>
    /// Gets or sets the specified row, supporting from-end indexing.
    /// </summary>
    /// <remarks>
    /// The getter returns a writable view over the row without copying.
    /// The setter replaces the entire row and requires a span whose length equals the column count.
    /// </remarks>
    /// <param name="row">The zero-based row index, or a from-end index.</param>
    /// <returns>A span over the elements of the specified row.</returns>
    /// <exception cref="IndexOutOfRangeException">The resolved row index is outside the matrix bounds.</exception>
    /// <exception cref="ArgumentException">The assigned span's length does not equal the column count.</exception>
    public Span<T> this[Index row]
    {
        get => this[row.IsFromEnd ? _rows - row.Value : row.Value];

        set => this[row.IsFromEnd ? _rows - row.Value : row.Value] = value;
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
        return _values[row * _columns + column];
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
        _values[row * _columns + column] = value;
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
    public RowMajorMatrix<T> Transpose()
    {
        if (_rows is 0 || _columns is 0)
        {
            return new RowMajorMatrix<T>(_columns, _rows);
        }

        var result = new RowMajorMatrix<T>(_columns, _rows);

        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns; column++)
            {
                result.UncheckedSet(column, row, UncheckedGet(row, column));
            }
        }

        return result;
    }

    /// <summary>
    /// Transposes this matrix in place by swapping elements across the main diagonal.
    /// </summary>
    /// <remarks>
    /// Throws an exception if the matrix is not square,
    /// as in-place transposition is only defined for square matrices.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The matrix is not square.</exception>
    public void TransposeInPlace()
    {
        if (!IsSquare)
            throw new InvalidOperationException("In-place transpose is only supported for square matrices.");

        for (int row = 0; row < _rows; row++)
        {
            for (int column = row + 1; column < _columns; column++)
            {
                T temp = UncheckedGet(row, column);
                UncheckedSet(row, column, UncheckedGet(column, row));
                UncheckedSet(column, row, temp);
            }
        }
    }

    /// <summary>
    /// Multiplies this matrix by another matrix.
    /// </summary>
    /// <param name="other">The matrix to multiply by.</param>
    /// <returns>A new matrix containing the matrix product.</returns>
    /// <exception cref="ArgumentException">The column count of this matrix does not match the row count of <paramref name="other" />.</exception>
    public RowMajorMatrix<T> MultiplyBy(RowMajorMatrix<T> other)
    {
        if (_columns != other._rows)
        {
            throw new ArgumentException(
                $"Cannot multiply a {_rows}x{_columns} matrix by a {other._rows}x{other._columns} matrix. Column count of the left matrix must match row count of the right matrix.",
                nameof(other));
        }

        if (_rows is 0 || other._columns is 0)
            return new RowMajorMatrix<T>(_rows, other._columns);

        if (_columns is 0)
        {
            var zero = new RowMajorMatrix<T>(_rows, other._columns);
            Array.Fill(zero._values, T.Zero);

            return zero;
        }

        T[] result = MatrixMultiplier.Multiply(_values, other._values, _rows, _columns, other._columns);
        return new RowMajorMatrix<T>(_rows, other._columns, result);
    }

    /// <summary>
    /// Multiplies every element of this matrix by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply each element by.</param>
    /// <returns>A new matrix containing the scaled elements.</returns>
    public RowMajorMatrix<T> MultiplyBy(T scalar)
    {
        if (_rows is 0 || _columns is 0)
            return new RowMajorMatrix<T>(_rows, _columns);

        T[] result = MatrixScalarMultiplier.Multiply(_values, scalar);
        return new RowMajorMatrix<T>(_rows, _columns, result);
    }

    /// <summary>
    /// Determines whether the matrix is diagonal.
    /// </summary>
    /// <returns><see langword="true"/> if all elements outside the main diagonal are zero;
    /// otherwise, <see langword="false"/>.</returns>
    public bool IsDiagonal()
    {
        if (_rows is <= 1 && _columns is <= 1)
        {
            return true;
        }

        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns; column++)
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
    /// <returns><see langword="true"/> if the matrix is square and contains ones on the diagonal
    /// and zeros elsewhere; otherwise,
    /// <see langword="false"/>.</returns>
    public bool IsIdentity()
    {
        if (!IsSquare)
            return false;

        if (_rows is 1)
        {
            return UncheckedGet(0, 0) == T.One;
        }

        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns; column++)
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
    /// <returns><see langword="true"/> if the matrix is square and symmetric; otherwise,
    /// <see langword="false"/>.</returns>
    public bool IsSymmetric()
    {
        if (!IsSquare)
            return false;

        for (int row = 0; row < _rows; row++)
        {
            for (int column = row + 1; column < _columns; column++)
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
        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns && column < row; column++)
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
        for (int row = 0; row < _rows; row++)
        {
            for (int column = row + 1; column < _columns; column++)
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
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool IsZero()
    {
        int length = _values.Length;

        if (length is 0)
            return true;

        ref T values = ref MemoryMarshal.GetArrayDataReference(_values);
        int i = 0;

        if (Vector.IsHardwareAccelerated && Vector<T>.IsSupported)
        {
            int width = Vector<T>.Count;
            var zero = Vector<T>.Zero;

            for (; i <= length - 4 * width; i += 4 * width)
            {
                if (!Vector.EqualsAll(Vector.LoadUnsafe(ref values, (nuint)i), zero) ||
                    !Vector.EqualsAll(Vector.LoadUnsafe(ref values, (nuint)(i + width)), zero) ||
                    !Vector.EqualsAll(Vector.LoadUnsafe(ref values, (nuint)(i + 2 * width)), zero) ||
                    !Vector.EqualsAll(Vector.LoadUnsafe(ref values, (nuint)(i + 3 * width)), zero))
                {
                    return false;
                }
            }

            for (; i <= length - width; i += width)
            {
                if (!Vector.EqualsAll(Vector.LoadUnsafe(ref values, (nuint)i), zero))
                    return false;
            }
        }

        for (; i <= length - 4; i += 4)
        {
            if (!T.IsZero(Unsafe.Add(ref values, i)) ||
                !T.IsZero(Unsafe.Add(ref values, i + 1)) ||
                !T.IsZero(Unsafe.Add(ref values, i + 2)) ||
                !T.IsZero(Unsafe.Add(ref values, i + 3)))
            {
                return false;
            }
        }

        for (; i < length; i++)
        {
            if (!T.IsZero(Unsafe.Add(ref values, i)))
                return false;
        }

        return true;
    }

    public bool IsSkewSymmetric()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Determines whether the matrix is a scalar matrix.
    /// </summary>
    /// <returns><see langword="true"/> if the matrix is a diagonal matrix whose diagonal elements are all equal;
    /// otherwise, <see langword="false"/>.</returns>
    public bool IsScalar()
    {
        if (!IsSquare)
            return false;

        if (_rows is 0)
            return true;

        T diagonal = UncheckedGet(0, 0);

        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns; column++)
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

    public bool IsInvertible()
    {
        throw new NotImplementedException();
    }

    public bool IsSingular()
    {
        if (!IsSquare)
        {
            throw new InvalidOperationException("Singularity is only defined for square matrices.");
        }

        return Determinant() == T.Zero;
    }

    public bool IsOrthogonal()
    {
        throw new NotImplementedException();
    }

    public bool IsIdempotent()
    {
        throw new NotImplementedException();
    }

    public bool IsNilpotent()
    {
        throw new NotImplementedException();
    }

    public bool IsInvolutory()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Gets the sum of the elements on the main diagonal.
    /// </summary>
    /// <returns>The sum of the elements on the main diagonal.</returns>
    /// <exception cref="InvalidOperationException">The matrix is not square.</exception>
    public T Trace()
    {
        if (!IsSquare)
            throw new InvalidOperationException("Trace is only defined for square matrices.");

        T accumulator = T.Zero;

        for (int i = 0; i < _rows; i++)
        {
            accumulator += UncheckedGet(i, i);
        }

        return accumulator;
    }

    public T Determinant()
    {
        if (!IsSquare)
        {
            throw new InvalidOperationException("Determinant is only defined for square matrices.");
        }

        return _rows switch
        {
            0 => T.One,
            1 => UncheckedGet(0, 0),
            2 => Determinant2x2(),
            3 => Determinant3x3(),
            _ => throw new NotImplementedException($"Determinant is not implemented for {_rows}x{_rows} matrices.")
        };
    }

    public int Rank()
    {
        throw new NotImplementedException();
    }

    public int Nullity()
    {
        throw new NotImplementedException();
    }

    IMatrix<T> IMatrix<T>.Transpose()
    {
        return Transpose();
    }

    public IMatrix<T> Inverse()
    {
        throw new NotImplementedException();
    }

    public IMatrix<T> Minor(int row, int column)
    {
        throw new NotImplementedException();
    }

    public T Cofactor(int row, int column)
    {
        throw new NotImplementedException();
    }

    public IMatrix<T> Adjugate()
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Adds another matrix to this matrix element-wise.
    /// </summary>
    /// <param name="other">The matrix to add.</param>
    /// <returns>A new matrix containing the element-wise sum.</returns>
    /// <exception cref="ArgumentException">The dimensions of <paramref name="other"/> do not match this matrix.</exception>
    public IMatrix<T> Add(IMatrix<T> other)
    {
        if (_rows != other.RowCount || _columns != other.ColumnCount)
        {
            throw new ArgumentException(
                $"Cannot add a {other.RowCount}x{other.ColumnCount} matrix to a {_rows}x{_columns} matrix. Dimensions must match.",
                nameof(other));
        }

        if (_rows is 0 || _columns is 0)
            return new RowMajorMatrix<T>(_rows, _columns);

        var result = new RowMajorMatrix<T>(_rows, _columns);

        if (other is RowMajorMatrix<T> otherMatrix)
        {
            for (int i = 0; i < _values.Length; i++)
            {
                result._values[i] = _values[i] + otherMatrix._values[i];
            }
        }
        else
        {
            for (int row = 0; row < _rows; row++)
            {
                for (int column = 0; column < _columns; column++)
                {
                    result.UncheckedSet(row, column, UncheckedGet(row, column) + other[row, column]);
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Subtracts another matrix from this matrix element-wise.
    /// </summary>
    /// <param name="other">The matrix to subtract.</param>
    /// <returns>A new matrix containing the element-wise difference.</returns>
    /// <exception cref="ArgumentException">The dimensions of <paramref name="other"/> do not match this matrix.</exception>
    public IMatrix<T> Subtract(IMatrix<T> other)
    {
        if (_rows != other.RowCount || _columns != other.ColumnCount)
        {
            throw new ArgumentException(
                $"Cannot subtract a {other.RowCount}x{other.ColumnCount} matrix from a {_rows}x{_columns} matrix. Dimensions must match.",
                nameof(other));
        }

        if (_rows is 0 || _columns is 0)
            return new RowMajorMatrix<T>(_rows, _columns);

        var result = new RowMajorMatrix<T>(_rows, _columns);

        if (other is RowMajorMatrix<T> otherMatrix)
        {
            for (int i = 0; i < _values.Length; i++)
            {
                result._values[i] = _values[i] - otherMatrix._values[i];
            }
        }
        else
        {
            for (int row = 0; row < _rows; row++)
            {
                for (int column = 0; column < _columns; column++)
                {
                    result.UncheckedSet(row, column, UncheckedGet(row, column) - other[row, column]);
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Adds two matrices element-wise.
    /// </summary>
    /// <param name="left">The first matrix.</param>
    /// <param name="right">The second matrix.</param>
    /// <returns>A new matrix containing the element-wise sum.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The dimensions of <paramref name="left"/> and <paramref name="right"/> do not match.</exception>
    public static RowMajorMatrix<T> operator +(RowMajorMatrix<T> left, RowMajorMatrix<T> right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        return (RowMajorMatrix<T>)left.Add(right);
    }

    /// <summary>
    /// Subtracts one matrix from another element-wise.
    /// </summary>
    /// <param name="left">The matrix to subtract from.</param>
    /// <param name="right">The matrix to subtract.</param>
    /// <returns>A new matrix containing the element-wise difference.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The dimensions of <paramref name="left"/> and <paramref name="right"/> do not match.</exception>
    public static RowMajorMatrix<T> operator -(RowMajorMatrix<T> left, RowMajorMatrix<T> right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        return (RowMajorMatrix<T>)left.Subtract(right);
    }

    /// <summary>
    /// Multiplies two matrices.
    /// </summary>
    /// <param name="left">The left matrix.</param>
    /// <param name="right">The right matrix.</param>
    /// <returns>A new matrix containing the matrix product.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="left"/> or <paramref name="right"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">The column count of <paramref name="left"/> does not match the row count of <paramref name="right"/>.</exception>
    public static RowMajorMatrix<T> operator *(RowMajorMatrix<T> left, RowMajorMatrix<T> right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        return left.MultiplyBy(right);
    }

    /// <summary>
    /// Multiplies every element of a matrix by a scalar value.
    /// </summary>
    /// <param name="matrix">The matrix to scale.</param>
    /// <param name="scalar">The scalar value to multiply each element by.</param>
    /// <returns>A new matrix containing the scaled elements.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="matrix"/> is <see langword="null"/>.</exception>
    public static RowMajorMatrix<T> operator *(RowMajorMatrix<T> matrix, T scalar)
    {
        ArgumentNullException.ThrowIfNull(matrix);

        return matrix.MultiplyBy(scalar);
    }

    /// <summary>
    /// Multiplies every element of a matrix by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply each element by.</param>
    /// <param name="matrix">The matrix to scale.</param>
    /// <returns>A new matrix containing the scaled elements.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="matrix"/> is <see langword="null"/>.</exception>
    public static RowMajorMatrix<T> operator *(T scalar, RowMajorMatrix<T> matrix)
    {
        ArgumentNullException.ThrowIfNull(matrix);

        return matrix.MultiplyBy(scalar);
    }

    public IMatrix<T> Multiply(IMatrix<T> other)
    {
        throw new NotImplementedException();
    }

    public IMatrix<T> Multiply(T scalar)
    {
        throw new NotImplementedException();
    }

    /// <summary>
    /// Calculates the determinant of the 2 x 2 matrix.
    /// </summary>
    /// <remarks>
    /// Call only after ensuring the matrix is 2-by-2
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
    /// Call only after ensuring the matrix is 3-by-3 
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

public static class Matrix
{
    /// <summary>
    /// Creates an identity matrix with the same dimensions as a square matrix.
    /// </summary>
    /// <typeparam name="T">The numeric type of the matrix elements.</typeparam>
    /// <param name="matrix">The square matrix that determines the dimensions of the identity matrix.</param>
    /// <returns>A square identity matrix with the same dimensions as <paramref name="matrix" />.</returns>
    /// <exception cref="ArgumentException"><paramref name="matrix" /> is not square.</exception>
    public static RowMajorMatrix<T> IdentityMatrixOf<T>(RowMajorMatrix<T> matrix) where T : INumberBase<T>
    {
        ArgumentNullException.ThrowIfNull(matrix);

        if (!matrix.IsSquare)
            throw new ArgumentException("An identity matrix must be square.", nameof(matrix));

        var result = new RowMajorMatrix<T>(matrix.RowCount, matrix.ColumnCount);

        for (int i = 0; i < matrix.RowCount; i++)
        {
            result.UncheckedSet(i, i, T.One);
        }

        return result;
    }

    /// <summary>
    /// Creates an empty matrix.
    /// </summary>
    /// <typeparam name="T">The numeric type of the matrix elements.</typeparam>
    /// <returns>A matrix with zero rows and zero columns.</returns>
    public static RowMajorMatrix<T> Empty<T>() where T : INumberBase<T> => new(0, 0);
}