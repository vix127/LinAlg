public class RowMajorMatrix<T> : IMatrix<T>
    public RowMajorMatrix(int rows, int columns)
    private RowMajorMatrix(int rows, int columns, T[] values)
    public RowMajorMatrix<T> Transpose()
            return new RowMajorMatrix<T>(_columns, _rows);
        var result = new RowMajorMatrix<T>(_columns, _rows);
    public RowMajorMatrix<T> MultiplyBy(RowMajorMatrix<T> other)
            return new RowMajorMatrix<T>(_rows, other._columns);
            var zero = new RowMajorMatrix<T>(_rows, other._columns);
        return new RowMajorMatrix<T>(_rows, other._columns, result);
    public RowMajorMatrix<T> MultiplyBy(T scalar)
            return new RowMajorMatrix<T>(_rows, _columns);
        return new RowMajorMatrix<T>(_rows, _columns, result);
            return new RowMajorMatrix<T>(_rows, _columns);
        var result = new RowMajorMatrix<T>(_rows, _columns);
        if (other is RowMajorMatrix<T> otherMatrix)
            return new RowMajorMatrix<T>(_rows, _columns);
        var result = new RowMajorMatrix<T>(_rows, _columns);
        if (other is RowMajorMatrix<T> otherMatrix)
    public static RowMajorMatrix<T> operator +(RowMajorMatrix<T> left, RowMajorMatrix<T> right)
        return (RowMajorMatrix<T>)left.Add(right);
    public static RowMajorMatrix<T> operator -(RowMajorMatrix<T> left, RowMajorMatrix<T> right)
        return (RowMajorMatrix<T>)left.Subtract(right);
    public static RowMajorMatrix<T> operator *(RowMajorMatrix<T> left, RowMajorMatrix<T> right)
    public static RowMajorMatrix<T> operator *(RowMajorMatrix<T> matrix, T scalar)
    public static RowMajorMatrix<T> operator *(T scalar, RowMajorMatrix<T> matrix)
    public static RowMajorMatrix<T> IdentityMatrixOf<T>(RowMajorMatrix<T> matrix) where T : INumberBase<T>
        var result = new RowMajorMatrix<T>(matrix.RowCount, matrix.ColumnCount);
    public static RowMajorMatrix<T> Empty<T>() where T : INumberBase<T> => new(0, 0);