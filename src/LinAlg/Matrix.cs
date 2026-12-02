using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace LinAlg;

public class Matrix<T> where T : INumberBase<T>
{
    private readonly int _rows;
    private readonly int _columns;
    private T[] _values;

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

    public bool IsDiagonal()
    {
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
}

public static class Matrix
{
    public static Matrix<T> IdentityMatrix<T>(Matrix<T> matrix) where T : INumberBase<T>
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
