 function [v] = vecd3(x)
v = [x(1,1);x(2,2);x(3,3);sqrt(2).*x(1,2);sqrt(2).*x(1,3);sqrt(2).*x(2,3)];
end