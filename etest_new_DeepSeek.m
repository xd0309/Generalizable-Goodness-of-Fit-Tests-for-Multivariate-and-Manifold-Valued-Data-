function [reject, Eorigin, E] = etest_new(x, y, A, alpha)
    % Get original E stat
    n = size(x, 1); % size of original sample
    m = size(y, 1); % size of simulation sample
    w = [x; y]; % combine two samples
    
    % Compute distances once
    D = squareform(pdist(w));
    
    % Sum of all distances
    Dsum = sum(D(:)); 
    
    % Distances within original sample and simulation sample
    Dx = D(1:n, 1:n);
    Dy = D(n+1:n+m, n+1:n+m);
    
    % Precompute sums
    Dxsum = sum(Dx(:));
    Dysum = sum(Dy(:));
    Dxysum = (Dsum - Dxsum - Dysum) / 2; % distances between original sample and simulation sample
    
    % Original E statistic
    Eorigin = 2 * Dxysum / (m * n) - Dxsum / (n^2) - Dysum / (m^2);
    
    % Permutation part
    Eperm = zeros(A, 1);
    for i = 1:A
        obsnew = randperm(n + m);
        Di = D(obsnew, obsnew);  % Reordered distance matrix
        
        % Calculate sums for permuted matrix
        Dsumi = sum(Di(:));
        Dxi = Di(1:n, 1:n); % Distances between original sample
        Dyi = Di(n+1:n+m, n+1:n+m); % Distances between simulation sample
        
        Dxsumi = sum(Dxi(:));
        Dysumi = sum(Dyi(:));
        Dxysumi = (Dsumi - Dxsumi - Dysumi) / 2;
        
        Eperm(i) = 2 * Dxysumi / (m * n) - Dxsumi / (n^2) - Dysumi / (m^2); % Permutation E stats
    end

    % Construct permutation distribution and test
    E = prctile(Eperm, 100 * (1 - alpha));
    reject = Eorigin > E; % Hypothesis rejection decision
end
