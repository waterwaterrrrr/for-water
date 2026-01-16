import cvxpy as cp
import numpy as np

def create_portfolio_optimizer(
    w0,                    # 初始权重
    w_min,                 # 权重下限
    w_max,                 # 权重上限
    factor_expo,           # 因子暴露矩阵
    f_max,                 # 因子暴露上限
    industry_mat=None,     # 行业矩阵
    max_turnover=None,     # 最大换手率
    max_holdings=None,     # 最大持仓数量
    max_turnover_industries=None,  # 最大换手行业数量
    cov_mat=None,          # 协方差矩阵
):
    """
    创建投资组合优化模型

    Parameters:
    -----------
    w0 : np.ndarray
        初始权重向量
    w_min : np.ndarray
        权重下限
    w_max : np.ndarray
        权重上限
    factor_expo : np.ndarray
        因子暴露矩阵 (n_assets x n_factors)
    f_max : np.ndarray
        因子暴露上限
    industry_mat : np.ndarray, optional
        行业矩阵
    max_turnover : float, optional
        最大换手率
    max_holdings : int, optional
        最大持仓数量
    max_turnover_industries : int, optional
        最大换手行业数量
    cov_mat : np.ndarray, optional
        协方差矩阵

    Returns:
    --------
    problem : cp.Problem
        CVXPY优化问题
    w : cp.Variable
        权重变量
    """
    n_assets = len(w0)

    # 定义变量
    w = cp.Variable(n_assets)

    # 约束条件集合
    constraints = [
        # 全仓约束
        cp.sum(w) == 1.0,

        # 跟踪误差
        # cp.quad_form(x, cov_mat) <= 0.02 ** 2,  # xxx

        # 换手约束
        # cp.norm1(w - w0) <= max_turnover,

        # 权重上下限
        w_max >= w,
        w >= w_min,

        # 因子暴露 50维度
        factor_expo.T @ w <= f_max,

        # 持仓数量约束
        # cp.sum(z) <= max_holdings,
        # w <= M * z,  # z是0-1变量，计数持仓数量

        # 前100个不能换手
        w[:100] - w0[:100] == 0,

        # 每个行业industry_turnover为正说明换手
        # industry_turnover >= industry_mat @ cp.abs(w - w0),

        # t是0-1变量，计数换手行业数量
        # industry_turnover <= M * t,

        # cp.sum(t) <= max_turnover_industries,
    ]

    # 定义目标函数 (需要根据实际情况定义)
    # 这里假设是最小化风险或最大化收益
    # objective = cp.Minimize(cp.quad_form(w, cov_mat))
    # 或者最大化预期收益
    # objective = cp.Maximize(expected_returns @ w)

    # 暂时返回约束和变量，具体目标函数需要根据需求定义
    return constraints, w


if __name__ == "__main__":
    # 示例使用
    n_assets = 500
    n_factors = 50

    # 生成示例数据
    np.random.seed(42)
    w0 = np.ones(n_assets) / n_assets  # 初始等权重
    w_min = np.zeros(n_assets)
    w_max = np.ones(n_assets) * 0.1  # 单只股票最大10%
    factor_expo = np.random.randn(n_assets, n_factors) * 0.1
    f_max = np.ones(n_factors) * 0.5

    constraints, w = create_portfolio_optimizer(
        w0=w0,
        w_min=w_min,
        w_max=w_max,
        factor_expo=factor_expo,
        f_max=f_max,
    )

    print(f"创建了 {len(constraints)} 个约束条件")
    print(f"优化变量维度: {w.shape}")
