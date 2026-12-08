% function [Likelyhood] = LL(V,W1,n,p)
% num = det(W1).^((n-p-1)/2);
% for i = 1:p
%     gamp(i) = pi.^(p.*(p-1)/4).*gamma((n+1-i)/2);
% end
% g = prod(gamp);
% den = 2.^((n.*p)/2).*det(V).^(n/2).*g;
% Exp = exp(-0.5.*trace(inv(V)*W1));
% Likelyhood = num.*Exp/den;
% end
%%
function [Likelyhood] = LL_le(V,W1,n,p)
num = (n-p-1)/2.*log(det(W1));
% for i = 1:p
%     loggamp(i) = p.*(p-1)/4.*pi+gamma((n+1-i)/2);
% end

g=logmvgamma(n/2,p);

%g = sum(loggamp);
den = (n.*p)/2.*log(2)+n/2.*log(det(V))+g;
Exp = -0.5.*trace(inv(V)*W1);
Likelyhood = num+Exp-den;
end