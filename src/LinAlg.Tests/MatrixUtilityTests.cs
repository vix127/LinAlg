using LinAlg;

namespace LinAlg.Tests;

public class MatrixUtilityTests
{
    [Fact]
    public void IdentityMatrix_SquareMatrix_ReturnsIdentityMatrix()
    {
        var source = new RowMajorMatrix<int>(3, 3);

        var identity = Matrix.IdentityMatrixOf(source);

        Assert.Equal(3, identity.RowCount);
        Assert.Equal(3, identity.ColumnCount);

        for (int row = 0; row < identity.RowCount; row++)
        {
            for (int column = 0; column < identity.ColumnCount; column++)
            {
                Assert.Equal(row == column ? 1 : 0, identity[row, column]);
            }
        }
    }

    [Fact]
    public void IdentityMatrix_DoesNotModifySource()
    {
        var source = new RowMajorMatrix<int>(2, 2);
        source[0, 0] = 5;
        source[1, 1] = 7;

        Matrix.IdentityMatrixOf(source);

        Assert.Equal(5, source[0, 0]);
        Assert.Equal(7, source[1, 1]);
        Assert.Equal(0, source[0, 1]);
        Assert.Equal(0, source[1, 0]);
    }

    [Fact]
    public void IdentityMatrix_ZeroSize_ReturnsEmptyMatrix()
    {
        var source = new RowMajorMatrix<int>(0, 0);

        var identity = Matrix.IdentityMatrixOf(source);

        Assert.Equal(0, identity.RowCount);
        Assert.Equal(0, identity.ColumnCount);
        Assert.Equal(0, identity.FlattenedLength);
    }

    [Fact]
    public void IdentityMatrix_Double_ReturnsIdentityMatrix()
    {
        var source = new RowMajorMatrix<double>(2, 2);

        var identity = Matrix.IdentityMatrixOf(source);

        Assert.Equal(1.0, identity[0, 0]);
        Assert.Equal(1.0, identity[1, 1]);
        Assert.Equal(0.0, identity[0, 1]);
        Assert.Equal(0.0, identity[1, 0]);
    }

    [Fact]
    public void IdentityMatrix_NonSquareMatrix_Throws()
    {
        var source = new RowMajorMatrix<int>(2, 3);

        Assert.Throws<ArgumentException>(() => Matrix.IdentityMatrixOf(source));
    }

    [Fact]
    public void IdentityMatrix_Null_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => Matrix.IdentityMatrixOf<int>(null!));
    }

    [Fact]
    public void Empty_ReturnsZeroByZeroMatrix()
    {
        var empty = Matrix.Empty<int>();

        Assert.Equal(0, empty.RowCount);
        Assert.Equal(0, empty.ColumnCount);
        Assert.Equal(0, empty.FlattenedLength);
        Assert.True(empty.IsSquare);
    }

    [Fact]
    public void Empty_AsSpan_ReturnsEmptySpan()
    {
        var empty = Matrix.Empty<int>();

        Assert.Empty(empty.AsSpan().ToArray());
    }

    [Fact]
    public void Empty_ReturnsNewInstanceEachCall()
    {
        var first = Matrix.Empty<int>();
        var second = Matrix.Empty<int>();

        Assert.NotSame(first, second);
    }

    [Fact]
    public void Empty_Double_ReturnsZeroByZeroMatrix()
    {
        var empty = Matrix.Empty<double>();

        Assert.Equal(0, empty.RowCount);
        Assert.Equal(0, empty.ColumnCount);
    }
}