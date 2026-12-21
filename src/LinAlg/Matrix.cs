using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace LinAlg;

public class Matrix<T> : IMatrix<T>
    where T : INumberBase<T>
{
    private readonly int _rows;
    private readonly int _columns;
    private readonly T[] _values;

    public int RowCount => _rows;
    public int ColumnCount => _columns;
    public long FlattenedLength => (long)_rows * _columns;
    public bool IsSquare => _rows == _columns;

    public Matrix(int rows, int columns)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);

        int length = checked(rows * columns);

        _rows = rows;
        _columns = columns;

        _values = new T[length];
    }

    private Matrix(int rows, int columns, T[] values)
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

            return _values[row * ColumnCount + column];
        }

        set
        {
            if ((uint)row >= (uint)_rows ||
                (uint)column >= (uint)_columns)
                throw new IndexOutOfRangeException("Row or column value out of bounds");

            _values[row * ColumnCount + column] = value;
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public T UncheckedGet(int row, int column)
    {
        return _values[row * ColumnCount + column];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void UncheckedSet(int row, int column, T value)
    {
        _values[row * ColumnCount + column] = value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> AsSpan()
    {
        return new(_values);
    }

    public Matrix<T> Transpose()
    {
        var result = new Matrix<T>(_columns, _rows);

        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns; column++)
            {
                result.UncheckedSet(column, row, _values[row * _columns + column]);
            }
        }

        return result;
    }

    public Matrix<T> MultiplyBy(Matrix<T> other)
    {
        if (_columns != other._rows)
        {
            throw new ArgumentException(
                $"Cannot multiply a {_rows}x{_columns} matrix by a {other._rows}x{other._columns} matrix. Column count of the left matrix must match row count of the right matrix.",
                nameof(other));
        }

        if (_rows is 0 || other._columns is 0)
            return new Matrix<T>(_rows, other._columns);

        if (_columns is 0)
        {
            var zero = new Matrix<T>(_rows, other._columns);
            Array.Fill(zero._values, T.Zero);

            return zero;
        }

        T[] result = MatrixMultiplier.Multiply(_values, other._values, _rows, _columns, other._columns);
        return new Matrix<T>(_rows, other._columns, result);
    }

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
                if (row != column && !T.IsZero(_values[row * _columns + column]))
                    return false;
            }
        }

        return true;
    }

    public bool IsIdentity()
    {
        if (!IsSquare)
            return false;

        if (_rows is 1 || _columns is 1)
        {
            return UncheckedGet(0, 0) == T.One;
        }

        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns; column++)
            {
                T value = _values[row * _columns + column];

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

    public bool IsSymmetric()
    {
        if (!IsSquare)
            return false;

        for (int row = 0; row < _rows; row++)
        {
            for (int column = row + 1; column < _columns; column++)
            {
                if (_values[row * _columns + column] != _values[column * _columns + row])
                    return false;
            }
        }

        return true;
    }

    public bool IsUpperTriangular()
    {
        for (int row = 0; row < _rows; row++)
        {
            for (int column = 0; column < _columns && column < row; column++)
            {
                if (!T.IsZero(_values[row * _columns + column]))
                    return false;
            }
        }

        return true;
    }

    public bool IsLowerTriangular()
    {
        for (int row = 0; row < _rows; row++)
        {
            for (int column = row + 1; column < _columns; column++)
            {
                if (!T.IsZero(_values[row * _columns + column]))
                    return false;
            }
        }

        return true;
    }

    public bool IsZero()
    {
        throw new NotImplementedException();
    }

    public bool IsSkewSymmetric()
    {
        throw new NotImplementedException();
    }

    public bool IsScalar()
    {
        throw new NotImplementedException();
    }

    public bool IsInvertible()
    {
        throw new NotImplementedException();
    }

    public bool IsSingular()
    {
        throw new NotImplementedException();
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

    public T Trace()
    {
        throw new NotImplementedException();
    }

    public T Determinant()
    {
        if (_rows is 2 && _columns is 2)
        {
            return UncheckedGet(0, 0) * UncheckedGet(1, 1) - UncheckedGet(0, 1) * UncheckedGet(1, 0);
        }

        throw new NotImplementedException();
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

    public IMatrix<T> Add(IMatrix<T> other)
    {
        throw new NotImplementedException();
    }

    public IMatrix<T> Subtract(IMatrix<T> other)
    {
        throw new NotImplementedException();
    }

    public IMatrix<T> Multiply(IMatrix<T> other)
    {
        throw new NotImplementedException();
    }

    public IMatrix<T> Multiply(T scalar)
    {
        throw new NotImplementedException();
    }
}

public static class Matrix
{
    public static Matrix<T> IdentityMatrixOf<T>(Matrix<T> matrix) where T : INumberBase<T>
    {
        ArgumentNullException.ThrowIfNull(matrix);

        if (!matrix.IsSquare)
            throw new ArgumentException("An identity matrix must be square.", nameof(matrix));

        var result = new Matrix<T>(matrix.RowCount, matrix.ColumnCount);

        for (int i = 0; i < matrix.RowCount; i++)
        {
            result.UncheckedSet(i, i, T.One);
        }

        return result;
    }
}
