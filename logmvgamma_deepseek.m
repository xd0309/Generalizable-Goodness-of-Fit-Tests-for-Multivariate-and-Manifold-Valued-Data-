%% 辅助函数: 对数多元Gamma函数 (近似)
function y = logmvgamma_deepseek(p, x)
    y = (p * (p - 1)/4) * log(pi) + sum(gammaln(x + (1 - (1:p)')/2));
end
