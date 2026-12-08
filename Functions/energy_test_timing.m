function [stat, p_value, time_perm] = energy_test_timing(X2, Y, A)
    % Energy test statistic with permutation (timing version)
    % X2: observed sample (n2 x d)
    % Y: simulated sample (n2 x d)
    % A: number of permutations
    % Outputs:
    %   stat: energy statistic
    %   p_value: permutation p-value
    %   time_perm: time spent on permutations (excluding distance matrix)
    
    Z = [X2; Y];
    N = size(Z, 1);
    n2 = size(X2, 1);
    n1 = size(Y, 1);
    
    % Compute pairwise distance matrix
    D = pdist2(Z, Z);
    
    % Compute energy statistic
    stat = compute_energy_statistic(D, n1, n2);
    
    % Permutation procedure (timing only the permutation part)
    t_start = tic;
    stats_perm = zeros(A, 1);
    for a = 1:A
        perm_idx = randperm(N);
        D_perm = D(perm_idx, perm_idx);
        stats_perm(a) = compute_energy_statistic(D_perm, n1, n2);
    end
    time_perm = toc(t_start);
    
    p_value = mean(stats_perm >= stat);
end

function stat = compute_energy_statistic(D, n1, n2)
    % Compute energy statistic from distance matrix
    % D: N x N distance matrix
    % n1: size of sample 1
    % n2: size of sample 2
    
    N = n1 + n2;
    
    % Within-group distances
    D11 = D(1:n1, 1:n1);
    D22 = D(n1+1:end, n1+1:end);
    
    % Between-group distances
    D12 = D(1:n1, n1+1:end);
    
    % Energy statistic
    term1 = 2 * sum(D12(:)) / (n1 * n2);
    term2 = sum(D11(:)) / (n1^2);
    term3 = sum(D22(:)) / (n2^2);
    
    stat = (n1 * n2 / N) * (term1 - term2 - term3);
end