function [t] = vecdS2(x)
%p = size(x,3);
s = size(x,1);
z = cell(s,1);
z{1} = [diag(x,0)];
for j = 2:s
z{j} = [sqrt(2).*diag(x,j-1)];
end
t = cell2mat(z);
