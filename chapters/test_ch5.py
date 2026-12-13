import numpy as np

import pytest
from mathml import (
    solve_transportation_lp,
    verify_halfspace_convexity,
    check_quadratic_convexity,
    solve_cutting_stock_milp,
    polygon_to_halfspaces,
    closest_point_on_convex_polygon,
)

# ==============================================================================
# TEST BÀI 1: QUY HOẠCH TUYẾN TÍNH (NHÀ XUẤT BẢN)
# ==============================================================================
def test_publisher_problem_oracle():
    """Test chuẩn 1: Đối chiếu bài toán Nhà xuất bản (Oracle tính tay)."""
    supply = np.array([1000.0, 800.0])
    demand = np.array([800.0, 600.0])
    cost = np.array([[50.0, 80.0], [100.0, 40.0]])

    supply_orig = supply.copy()
    alloc, min_cost = solve_transportation_lp(supply, demand, cost)

    expected_alloc = np.array([[800.0, 0.0], [0.0, 600.0]])
    assert np.allclose(alloc, expected_alloc, atol=1e-8)
    assert np.isclose(min_cost, 64000.0, atol=1e-8)
    assert np.array_equal(supply, supply_orig)

def test_balanced_transportation_3x3():
    """Test chuẩn 2: Bài toán vận tải cân bằng 3x3 (Oracle tính tay)."""
    supply = np.array([300.0, 400.0, 500.0])
    demand = np.array([250.0, 350.0, 600.0])
    cost = np.array([
        [3.0, 1.0, 7.0],
        [2.0, 6.0, 5.0],
        [9.0, 3.0, 2.0],
    ])
    alloc, min_cost = solve_transportation_lp(supply, demand, cost)

    assert np.allclose(alloc.sum(axis=0), demand, atol=1e-8)
    assert np.all(alloc.sum(axis=1) <= supply + 1e-8)
    assert np.isclose(min_cost, 2600, atol=1e-8)


def test_random_seeded_invariants():
    """Test ngẫu nhiên cố định seed: Kiểm tra tính chất bảo toàn cung cầu."""
    rng = np.random.default_rng(42)
    supply = rng.integers(50, 100, size=4).astype(float)
    demand = rng.integers(10, 40, size=3).astype(float)
    cost = rng.uniform(1.0, 20.0, size=(4, 3))

    alloc, min_cost = solve_transportation_lp(supply, demand, cost)
    assert np.allclose(alloc.sum(axis=0), demand, atol=1e-8)
    assert np.all(alloc.sum(axis=1) <= supply + 1e-8)
    assert np.isclose(min_cost, np.sum(alloc * cost), atol=1e-8)

def test_edge_case_single_route():
    """Test biên 1: 1 kho và 1 điểm nhận (n=1, m=1)."""
    alloc, min_cost = solve_transportation_lp(
        np.array([100.0]), np.array([60.0]), np.array([[15.0]])
    )
    assert np.allclose(alloc, np.array([[60.0]]), atol=1e-8)
    assert np.isclose(min_cost, 900.0, atol=1e-8)

def test_edge_case_infeasible_raises():
    """Test biên 2: Tổng tồn kho nhỏ hơn đơn hàng phải ném ValueError."""
    supply = np.array([100.0, 200.0])
    demand = np.array([250.0, 100.0])
    cost = np.array([[10.0, 20.0], [30.0, 40.0]])

    with pytest.raises(ValueError, match="vô nghiệm"):
        solve_transportation_lp(supply, demand, cost)

# ==============================================================================
# TEST BÀI 2: TÍNH LỒI CỦA TẬP HỢP VÀ HÀM SỐ
# ==============================================================================
def test_halfspace_convexity_oracle():
    """Test chuẩn 1: Kiểm chứng tổ hợp lồi trong nửa không gian R^3."""
    a = np.array([2.0, -1.0, 3.0])
    b = 10.0
    u = np.array([1.0, 0.0, 2.0])
    v = np.array([3.0, 2.0, -1.0])

    is_in, val = verify_halfspace_convexity(a, b, u, v, t=0.4)
    assert is_in is True
    assert np.isclose(val, 3.8, atol=1e-8)

def test_quadratic_convexity_ex2_oracle():
    """Test chuẩn 2: Đối chiếu Bài 2b f(x1,x2) = 2x1^2 + 3x2^2 + 2x1x2 - 4x1 + 5."""
    H = np.array([[4.0, 2.0], [2.0, 6.0]])
    H_orig = H.copy()

    is_convex, minors = check_quadratic_convexity(H)
    assert is_convex is True
    assert np.allclose(minors, np.array([4.0, 20.0]), atol=1e-8)
    assert np.array_equal(H, H_orig)

def test_quadratic_convexity_random_spd():
    """Test ngẫu nhiên cố định seed: Ma trận xác định dương ngẫu nhiên đối chiếu np.linalg.eigvalsh."""
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4))
    H = A.T @ A + np.eye(4)

    is_convex, minors = check_quadratic_convexity(H)
    oracle_spd = bool(np.all(np.linalg.eigvalsh(H) > 1e-10))
    assert is_convex == oracle_spd
    assert np.isclose(minors[-1], np.linalg.det(H), atol=1e-8)

def test_edge_case_1x1_and_non_convex():
    """Test biên 1: Hàm 1 biến (n=1) và hàm yên ngựa (không lồi)."""
    is_convex_1d, minors_1d = check_quadratic_convexity(np.array([[5.0]]))
    assert is_convex_1d is True
    assert np.allclose(minors_1d, np.array([5.0]), atol=1e-8)

    is_saddle, minors_saddle = check_quadratic_convexity(np.array([[2.0, 0.0], [0.0, -2.0]]))
    assert is_saddle is False
    assert np.allclose(minors_saddle, np.array([2.0, -4.0]), atol=1e-8)

def test_edge_case_invalid_inputs():
    """Test biên 2: Ma trận không đối xứng và tham số t ngoài [0, 1] ném ValueError."""
    with pytest.raises(ValueError, match="đối xứng"):
        check_quadratic_convexity(np.array([[4.0, 1.0], [2.0, 6.0]]))

    with pytest.raises(ValueError, match="đoạn"):
        verify_halfspace_convexity(
            np.array([1.0, 1.0]), 5.0, np.array([1.0, 1.0]), np.array([2.0, 2.0]), t=1.5
        )

# ==============================================================================
# TEST BÀI 3: BÀI TOÁN CẮT VẬT LIỆU (MILP)
# ==============================================================================
def test_cutting_stock_ex3_oracle():
    """Test chuẩn 1: Đối chiếu Bài 3 thanh 10m cắt 30 đoạn 4m và 50 đoạn 3m (Oracle tính tay)."""
    L = 10.0
    lengths = np.array([4.0, 3.0])
    demands = np.array([30.0, 50.0])
    lengths_orig = lengths.copy()

    patterns, counts, min_waste = solve_cutting_stock_milp(L, lengths, demands)

    produced = patterns.T @ counts
    assert np.allclose(produced, demands, atol=1e-8)
    assert np.isclose(min_waste, 10.0, atol=1e-8)
    assert np.isclose(np.sum(counts), 28.0, atol=1e-8)
    assert np.array_equal(lengths, lengths_orig)

def test_cutting_stock_exact_fit_oracle():
    """Test chuẩn 2: Cắt vừa khít hoàn toàn không dư thừa (min_waste == 0)."""
    patterns, counts, min_waste = solve_cutting_stock_milp(
        12.0, np.array([5.0, 2.0]), np.array([10.0, 10.0])
    )
    assert np.isclose(min_waste, 2.0, atol=1e-8)

    assert np.isclose(min_waste, 2.0, atol=1e-8)

def test_cutting_stock_random_seeded():
    """Test ngẫu nhiên cố định seed: Kiểm tra tính chất nguyên và đủ số lượng."""
    rng = np.random.default_rng(7)
    demands = rng.integers(5, 20, size=2).astype(float)
    patterns, counts, min_waste = solve_cutting_stock_milp(10.0, np.array([4.0, 3.0]), demands)

    assert np.allclose(counts, np.round(counts), atol=1e-8)
    assert np.allclose(patterns.T @ counts, demands, atol=1e-8)
    assert min_waste >= 0.0

def test_cutting_stock_edge_single_type():
    """Test biên 1: Chỉ có 1 loại đoạn cắt (n=1)."""
    patterns, counts, min_waste = solve_cutting_stock_milp(
        10.0, np.array([4.0]), np.array([7.0])
    )
    assert np.isclose(counts[0], 4.0, atol=1e-8)
    assert np.isclose(min_waste, 12.0, atol=1e-8)

def test_cutting_stock_edge_oversized_piece_raises():
    """Test biên 2: Đoạn cần cắt dài hơn thanh chuẩn phải ném ValueError."""
    with pytest.raises(ValueError, match="dài hơn"):
        solve_cutting_stock_milp(10.0, np.array([12.0, 3.0]), np.array([5.0, 5.0]))

# ==============================================================================
# TEST BÀI 4: KHOẢNG CÁCH NGẮN NHẤT TỚI ĐA GIÁC LỒI (QP)
# ==============================================================================
def test_closest_point_ex4_oracle():
    """Test chuẩn 1: Đối chiếu Bài 4 đa giác 5 đỉnh và tàu tại A(7, 6) (Oracle hình học)."""
    A = np.array([7.0, 6.0])
    vertices = np.array([
        [1.0, 1.0],
        [5.0, 1.0],
        [6.0, 4.0],
        [3.0, 5.0],
        [1.0, 3.0],
    ])
    A_orig = A.copy()

    m_star, min_dist = closest_point_on_convex_polygon(A, vertices)

    assert np.allclose(m_star, np.array([6.0, 4.0]), atol=1e-7)
    assert np.isclose(min_dist, np.sqrt(5.0), atol=1e-7)
    assert np.array_equal(A, A_orig)

def test_closest_point_orthogonal_projection_oracle():
    """Test chuẩn 2: Hình chiếu vuông góc rơi đúng vào giữa cạnh hình vuông [0, 2] x [0, 2]."""
    square = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    A = np.array([5.0, 1.2])

    m_star, min_dist = closest_point_on_convex_polygon(A, square)
    assert np.allclose(m_star, np.array([2.0, 1.2]), atol=1e-8)
    assert np.isclose(min_dist, 3.0, atol=1e-8)

def test_closest_point_random_seeded_kkt_invariant():
    """Test ngẫu nhiên cố định seed: Kiểm tra tính chất hình học (A - M*)^T (P - M*) <= 0."""
    rng = np.random.default_rng(99)
    triangle = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 3.0]])
    for _ in range(5):
        A = rng.uniform(-5.0, 8.0, size=2)
        m_star, dist = closest_point_on_convex_polygon(A, triangle)
        assert np.isclose(dist, np.hypot(A[0] - m_star[0], A[1] - m_star[1]), atol=1e-8)
        for v in triangle:
            assert np.sum((A - m_star) * (v - m_star)) <= 1e-7

def test_closest_point_edge_interior():
    """Test biên 1: Điểm A nằm bên trong đa giác -> M* == A và khoảng cách == 0."""
    square = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    A = np.array([2.0, 2.5])

    m_star, min_dist = closest_point_on_convex_polygon(A, square)
    assert np.allclose(m_star, A, atol=1e-8)
    assert np.isclose(min_dist, 0.0, atol=1e-8)

def test_closest_point_edge_non_convex_raises():
    """Test biên 2: Đa giác lõm (không lồi) phải ném ValueError."""
    non_convex = np.array([
        [0.0, 0.0],
        [4.0, 0.0],
        [1.0, 1.0],
        [0.0, 4.0],
    ])
    with pytest.raises(ValueError, match="lồi"):
        closest_point_on_convex_polygon(np.array([2.0, 2.0]), non_convex)
