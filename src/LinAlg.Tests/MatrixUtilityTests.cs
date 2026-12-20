using LinAlg;

namespace LinAlg.Tests;

public class MatrixUtilityTests
{
    [Fact]
    public void IdentityMatrix_SquareMatrix_ReturnsIdentityMatrix()
    {
        var source = new Matrix<int>(3, 3);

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
        var source = new Matrix<int>(2, 2);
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
        var source = new Matrix<int>(0, 0);

        var identity = Matrix.IdentityMatrixOf(source);

        Assert.Equal(0, identity.RowCount);
        Assert.Equal(0, identity.ColumnCount);
        Assert.Equal(0, identity.FlattenedLength);
    }

    [Fact]
    public void IdentityMatrix_Double_ReturnsIdentityMatrix()
    {
        var source = new Matrix<double>(2, 2);

        var identity = Matrix.IdentityMatrixOf(source);

        Assert.Equal(1.0, identity[0, 0]);
        Assert.Equal(1.0, identity[1, 1]);
        Assert.Equal(0.0, identity[0, 1]);
        Assert.Equal(0.0, identity[1, 0]);
    }

    [Fact]
    public void IdentityMatrix_NonSquareMatrix_Throws()
    {
        var source = new Matrix<int>(2, 3);

        Assert.Throws<ArgumentException>(() => Matrix.IdentityMatrixOf(source));
    }

    [Fact]
    public void IdentityMatrix_Null_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => Matrix.IdentityMatrixOf<int>(null!));
    }
}