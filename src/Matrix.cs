using System;
using System.Numerics;

namespace LinAlg;

public class Matrix<T> where T : INumberBase<T>
{
    private readonly int _rows;
    private readonly int _columns;
    private T[,] _values;

    public int RowCount => _rows;
    public int ColumnCount => _columns;
    public long FlattenedLength => (long)_rows * _columns;

    public Matrix(int rows, int columns)
    {
        _rows = rows;
        _columns = columns;

        _values = new T[_rows, _columns];
    }

    public T this[int rowIndex, int columnIndex]
    {
        get
        {
            if (rowIndex is < 0 || rowIndex >= _rows)
                throw new IndexOutOfRangeException($"Row index {rowIndex} is out of range.");

            if (columnIndex is < 0 || columnIndex >= _columns)
                throw new IndexOutOfRangeException($"Column index {columnIndex} is out of range.");

            return _values[rowIndex, columnIndex] = _values[rowIndex, columnIndex];
        }

        set
        {
            if (rowIndex is < 0 || rowIndex >= _rows)
                throw new IndexOutOfRangeException($"Row index {rowIndex} is out of range.");

            if (columnIndex is < 0 || columnIndex >= _columns)
                throw new IndexOutOfRangeException($"Column index {columnIndex} is out of range.");

            _values[rowIndex, columnIndex] = value;
        }
    }
}
